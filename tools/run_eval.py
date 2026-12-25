"""Unified one-command quality evaluation & threshold calibration for face-quality-lite.

Runs up to 3 streamlined modules depending on available/passed data directories:
    1. Held-out Synthetic Physical Sweep (`--clean-dir`, auto-detected at `data/eval/celebahq_clean`):
       Tests benign false-reject controls (noise / JPEG / WB shift) + 9 physical degradations
       applied in full-image space (defocus disk, curved shake, low-light ISP, overexposure,
       side-lighting, sunglasses, skin-hand eye, mask, skin-hand mouth).
    2. Real-Photo Recognition Utility / EDC (`--pairs-dir`, auto-detected at `data/eval/xqlfw`):
       Measures how much ArcFace recognition error (FNMR @ fixed FMR) drops after applying
       your YAML hard quality gate, and compares total_score vs free ArcFace feature_norm.
    3. Real Accessories & Custom Field Calibration (`--labeled-dir` / `--labeled-csv`,
       auto-detected at `data/eval/real_attrs`):
       Reports clear-eyeglasses pass rate, real sunglasses/mask/blur intercept rates, and
       recommends copy-pasteable YAML thresholds at FRR = 1% / 2% / 5% on good photos.

Always outputs:
    - `eval_report.md`    : One-page executive report + recommended YAML block
    - `contact_sheet.jpg` : Visual inspection grid of Rejected vs Borderline-Accepted faces
    - `sweep_curves.png` & `edc_curve.png` (when corresponding modules run)

Usage:
    # Run everything downloaded under data/eval/
    python3 tools/run_eval.py --config configs/strict_stream.yaml --compare-config configs/loose_static.yaml

    # Evaluate & calibrate thresholds on your own field folder (containing good/ and bad*/ subfolders)
    python3 tools/run_eval.py --config configs/strict_stream.yaml --labeled-dir path/to/my_photos
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from face_pipeline.config import PipelineConfig  # noqa: E402
from face_pipeline.detector_yunet import load_image_exif_bgr, rotate_image_cw  # noqa: E402
from face_pipeline.matcher import cosine_similarity  # noqa: E402
from face_pipeline.types import ErrorCode  # noqa: E402

from evaluation.datasets import (  # noqa: E402
    CleanGalleryItem,
    LabeledSample,
    VerificationPair,
    load_labeled_csv,
    load_labeled_folder,
    load_verification_pairs,
    select_clean_gallery,
)
from evaluation.metrics import (  # noqa: E402
    EDCCurve,
    HardGatePoint,
    auc_score,
    compute_edc,
    compute_hard_gate_point,
    describe,
    random_baseline_edc,
    similarity_threshold_at_fmr,
    spearman,
    threshold_at_frr,
    two_sided_light_thresholds,
)
from evaluation.physical_degradations import (  # noqa: E402
    BENIGN_CONTROLS,
    PHYSICAL_SUITES,
    extract_severity_score,
)
from evaluation.scorer import FaceScorer, ScoreRecord  # noqa: E402
from evaluation.visualizer import (  # noqa: E402
    plot_edc_curves,
    plot_sweep_curves,
    render_contact_sheet,
)


# ---------------------------------------------------------------------------
# Module 1: Held-out physical degradation & benign false-rejection sweep
# ---------------------------------------------------------------------------


def _ceil_3(val: float) -> float:
    if not np.isfinite(val):
        return float("nan")
    return math.ceil(float(val) * 1000.0 - 1e-12) / 1000.0


def _floor_3(val: float) -> float:
    if not np.isfinite(val):
        return float("nan")
    return math.floor(float(val) * 1000.0 + 1e-12) / 1000.0


def _load_aligned_frame_bgr(path: Path, rotation_applied: int) -> np.ndarray:
    """Load image in the exact rotated working frame matching ScoreRecord.landmarks."""
    bgr = load_image_exif_bgr(path)
    return rotate_image_cw(bgr, rotation_applied) if rotation_applied else bgr


def run_physical_sweep(
    clean_items: Sequence[CleanGalleryItem],
    scorer: FaceScorer,
    out_dir: Path,
    freeze_landmarks: bool = False,
    seed: int = 2026,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Tuple[ScoreRecord, str]]]:
    """Run benign controls + graded physical degradations on unseen clean base images.

    Streams one image at a time (O(1) peak image RAM) and aligns each loaded image to
    `baseline_record.rotation_applied` so landmarks and degradations share one frame.
    """
    visual_pool: List[Tuple[ScoreRecord, str]] = []
    n = len(clean_items)

    # Accumulators for benign controls
    benign_acc: List[Dict[str, Any]] = [
        {"qual_rej": 0, "blur_rej": 0, "det_miss": 0, "blur_vals": []}
        for _ in BENIGN_CONTROLS
    ]
    # Accumulators for [suite_idx][level_idx]
    suite_acc: List[List[Dict[str, Any]]] = [
        [
            {
                "raw_target_vals": [],
                "sev_vals": [],
                "blur_crosstalk": [],
                "eye_crosstalk": [],
                "qual_rej": 0,
                "det_miss": 0,
            }
            for _ in suite.levels
        ]
        for suite in PHYSICAL_SUITES
    ]

    for img_i, item in enumerate(clean_items):
        base_rec = item.baseline_record
        lm = base_rec.landmarks
        assert lm is not None
        bgr = _load_aligned_frame_bgr(item.path, base_rec.rotation_applied)

        # 1A. Benign negative controls
        for b_idx, case in enumerate(BENIGN_CONTROLS):
            acc = benign_acc[b_idx]
            if case.name == "clean":
                rec = base_rec
            else:
                rng = np.random.default_rng(seed + 100_000 * b_idx + img_i)
                pert = case.fn(bgr, lm, case.param, rng)
                rec = scorer.score_image(
                    pert,
                    frozen_landmarks=lm if freeze_landmarks else None,
                    keep_image=(img_i < 8),
                    keep_embedding=False,
                    extract_feature=False,
                    source_path=f"{item.path.name}:{case.name}",
                )
            if img_i < 4 and rec.aligned_rgb_112 is not None:
                visual_pool.append((rec, case.name))
            if not rec.detected:
                acc["det_miss"] += 1
                acc["qual_rej"] += 1
            else:
                acc["blur_vals"].append(rec.blur)
                if not rec.quality_ok:
                    acc["qual_rej"] += 1
                if rec.quality_code == ErrorCode.BLURRY:
                    acc["blur_rej"] += 1

        # 1B. Graded physical degradations
        for s_idx, suite in enumerate(PHYSICAL_SUITES):
            for lv_idx, lv_param in enumerate(suite.levels):
                acc = suite_acc[s_idx][lv_idx]
                if lv_idx == 0:
                    rec = base_rec
                else:
                    rng = np.random.default_rng(seed + 1_000_000 * (s_idx + 1) + 10_000 * lv_idx + img_i)
                    deg = suite.fn(bgr, lm, lv_param, rng)
                    rec = scorer.score_image(
                        deg,
                        frozen_landmarks=lm if freeze_landmarks else None,
                        keep_image=(lv_idx in (2, len(suite.levels) - 1) and img_i < 3),
                        keep_embedding=False,
                        extract_feature=False,
                        source_path=f"{item.path.name}:{suite.name}_L{lv_idx}",
                    )
                    if lv_idx in (2, len(suite.levels) - 1) and img_i < 2 and rec.aligned_rgb_112 is not None:
                        visual_pool.append((rec, f"{suite.name[:7]}_L{lv_idx}"))

                if not rec.detected:
                    acc["det_miss"] += 1
                    acc["qual_rej"] += 1
                    continue

                if not rec.quality_ok:
                    acc["qual_rej"] += 1

                raw_val = float(getattr(rec, suite.target_metric))
                sev_val = extract_severity_score(suite, raw_val)
                acc["raw_target_vals"].append(raw_val)
                acc["sev_vals"].append(sev_val)
                acc["blur_crosstalk"].append(rec.blur)
                acc["eye_crosstalk"].append(rec.occ_eye)

        if (img_i + 1) % 25 == 0 or (img_i + 1) == n:
            print(f"      [1/3] Sweep progress: {img_i + 1}/{n} portraits", flush=True)

    benign_summary: List[Dict[str, Any]] = []
    for b_idx, case in enumerate(BENIGN_CONTROLS):
        acc = benign_acc[b_idx]
        benign_summary.append(
            {
                "name": case.name,
                "label_zh": case.label_zh,
                "n": n,
                "quality_reject_rate": acc["qual_rej"] / max(n, 1),
                "blurry_trigger_rate": acc["blur_rej"] / max(n, 1),
                "det_miss_rate": acc["det_miss"] / max(n, 1),
                "blur_p50": describe(acc["blur_vals"])["p50"],
            }
        )

    sweep_rows: List[Dict[str, Any]] = []
    plot_data: Dict[str, List[Dict[str, float]]] = {}
    for s_idx, suite in enumerate(PHYSICAL_SUITES):
        all_levels_x: List[float] = []
        all_sev_scores: List[float] = []
        suite_plot_entries: List[Dict[str, float]] = []

        for lv_idx, lv_param in enumerate(suite.levels):
            acc = suite_acc[s_idx][lv_idx]
            for sv in acc["sev_vals"]:
                all_levels_x.append(float(lv_idx))
                all_sev_scores.append(sv)

            stats = describe(acc["raw_target_vals"])
            entry = {
                "suite": suite.name,
                "label_zh": suite.label_zh,
                "target_metric": suite.target_metric,
                "level_idx": lv_idx,
                "level_param": lv_param,
                "n": n,
                "n_detected": len(acc["raw_target_vals"]),
                "det_miss_rate": acc["det_miss"] / max(n, 1),
                "quality_reject_rate": acc["qual_rej"] / max(n, 1),
                "p10": stats["p10"],
                "p50": stats["p50"],
                "p90": stats["p90"],
                "blur_p50": describe(acc["blur_crosstalk"])["p50"],
                "occ_eye_p50": describe(acc["eye_crosstalk"])["p50"],
                "spearman": float("nan"),
                "auc_max_vs_0": float("nan"),
            }
            sweep_rows.append(entry)
            suite_plot_entries.append(entry)

        lv0_scores = suite_acc[s_idx][0]["sev_vals"]
        lv_max_scores = suite_acc[s_idx][-1]["sev_vals"]
        rho = spearman(all_levels_x, all_sev_scores)
        auc_hi = auc_score(lv0_scores, lv_max_scores)
        for e in sweep_rows[-len(suite.levels) :]:
            e["spearman"] = rho
            e["auc_max_vs_0"] = auc_hi
        plot_data[f"{suite.name} (ρ={rho:.2f})"] = suite_plot_entries

    # Save CSV & plot
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "sweep_summary.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(sweep_rows[0].keys()))
        writer.writeheader()
        writer.writerows(sweep_rows)
    plot_sweep_curves(plot_data, out_dir / "sweep_curves.png")
    return benign_summary, sweep_rows, visual_pool


# ---------------------------------------------------------------------------
# Module 2A: Real-photo Recognition Utility (EDC + YAML Hard-Gate Operating Points)
# ---------------------------------------------------------------------------


def _check_record_against_config(rec: ScoreRecord, cfg: PipelineConfig) -> Tuple[bool, bool]:
    """Evaluate (quality_ok, full_pipeline_ok) of an already-computed ScoreRecord under another YAML."""
    if not rec.detected:
        return False, False
    q = cfg.quality
    qual_ok = not (
        rec.blur > q.max_blur
        or rec.light < q.min_light
        or rec.light > q.max_light
        or rec.occ_eye > q.max_occ_eye
        or rec.occ_mouth > q.max_occ_mouth
        or rec.yinyang > q.max_yinyang
    )
    if rec.used_prealigned:
        geom_ok = True
        det_ok = True
    else:
        geom_ok = (
            rec.face_width >= cfg.detect.min_face_width
            and rec.face_height >= cfg.detect.min_face_height
            and rec.pose_valid
            and abs(rec.roll) <= cfg.geometry.max_roll
            and abs(rec.yaw) <= cfg.geometry.max_yaw
            and abs(rec.pitch) <= cfg.geometry.max_pitch
            and rec.in_safe_bound
        )
        det_ok = rec.det_score >= cfg.detect.high_score
    feat_ok = cfg.feature.min_feature_norm <= 0.0 or rec.feature_norm >= cfg.feature.min_feature_norm
    return qual_ok, (geom_ok and qual_ok and det_ok and feat_ok)


def run_edc_evaluation(
    pairs: Sequence[VerificationPair],
    scorer: FaceScorer,
    out_dir: Path,
    prealigned_112: str = "auto",
    target_fmr: float = 1e-3,
    degrade_probe_prob: float = 0.0,
    compare_cfg: Optional[Tuple[str, PipelineConfig]] = None,
    seed: int = 2026,
) -> Tuple[Dict[str, Any], List[Tuple[ScoreRecord, str]]]:
    """Evaluate recognition FNMR before/after quality gating and generate EDC curves."""
    if scorer.extractor is None:
        raise RuntimeError("ArcFace model must be configured in YAML to run recognition EDC evaluation.")

    unique_paths = sorted({p.path_a for p in pairs} | {p.path_b for p in pairs})
    cache: Dict[Path, ScoreRecord] = {}
    visual_pool: List[Tuple[ScoreRecord, str]] = []

    for idx, p in enumerate(unique_paths):
        keep_img = idx < 80 or (idx % max(1, len(unique_paths) // 60) == 0)
        rec = scorer.score_file(p, prealigned_112=prealigned_112, keep_image=keep_img, keep_embedding=True)
        cache[p] = rec
        if keep_img and rec.aligned_rgb_112 is not None:
            visual_pool.append((rec, "pairs"))
        if (idx + 1) % 1500 == 0 or (idx + 1) == len(unique_paths):
            print(f"      [2/3] Scored {idx + 1}/{len(unique_paths)} unique pair images", flush=True)

    rng = np.random.default_rng(seed)
    gen_sims: List[float] = []
    imp_sims: List[float] = []
    gen_q_total: List[float] = []
    gen_q_norm: List[float] = []
    gen_q_blur: List[float] = []
    gen_q_occ: List[float] = []
    gen_pass_qual: List[bool] = []
    gen_pass_full: List[bool] = []
    gen_pass_cmp_qual: List[bool] = []
    degraded_count = 0

    for pair_i, pair in enumerate(pairs):
        ra = cache[pair.path_a]
        rb = cache[pair.path_b]

        # Optional random probe degradation when benchmarking on clean verification folders
        if degrade_probe_prob > 0.0 and rng.random() < degrade_probe_prob and rb.landmarks is not None:
            bgr_b = _load_aligned_frame_bgr(pair.path_b, rb.rotation_applied)
            suite = PHYSICAL_SUITES[int(rng.integers(0, len(PHYSICAL_SUITES)))]
            lv = suite.levels[int(rng.integers(2, len(suite.levels)))]
            deg_b = suite.fn(bgr_b, rb.landmarks, lv, rng)
            rb = scorer.score_image(
                deg_b,
                keep_image=(pair_i < 24),
                keep_embedding=True,
                source_path=str(pair.path_b),
            )
            degraded_count += 1
            if pair_i < 24 and rb.aligned_rgb_112 is not None:
                visual_pool.append((rb, f"deg_{suite.name[:5]}"))

        if ra.embedding is not None and rb.embedding is not None:
            sim = cosine_similarity(ra.embedding, rb.embedding)
        else:
            sim = -1.0  # undetected face fails verification

        if not pair.is_same:
            if ra.embedding is not None and rb.embedding is not None:
                imp_sims.append(sim)
            continue

        gen_sims.append(sim)
        if ra.detected and rb.detected:
            gen_q_total.append(min(ra.total_score, rb.total_score))
            gen_q_norm.append(min(ra.feature_norm, rb.feature_norm))
            gen_q_blur.append(min(1.0 - ra.blur, 1.0 - rb.blur))
            gen_q_occ.append(min(1.0 - max(ra.occ_eye, ra.occ_mouth), 1.0 - max(rb.occ_eye, rb.occ_mouth)))
        else:
            gen_q_total.append(-np.inf)
            gen_q_norm.append(-np.inf)
            gen_q_blur.append(-np.inf)
            gen_q_occ.append(-np.inf)

        gen_pass_qual.append(ra.quality_ok and rb.quality_ok)
        gen_pass_full.append(ra.pipeline_ok and rb.pipeline_ok)
        if compare_cfg is not None:
            qa_ok, _ = _check_record_against_config(ra, compare_cfg[1])
            qb_ok, _ = _check_record_against_config(rb, compare_cfg[1])
            gen_pass_cmp_qual.append(qa_ok and qb_ok)

    if degrade_probe_prob > 0.0 and degraded_count == 0:
        print(
            "      [Warning] --degrade-probe > 0 had no effect because pair images were scored as "
            "prealigned 112x112 without landmarks (pass full-frame images or --prealigned-112 no).",
            flush=True,
        )

    if not gen_sims or not imp_sims:
        raise ValueError(f"Need both genuine ({len(gen_sims)}) and impostor ({len(imp_sims)}) pairs for EDC.")

    eff_fmr = max(target_fmr, 1.0 / len(imp_sims))
    sim_thr = similarity_threshold_at_fmr(imp_sims, target_fmr=eff_fmr)

    curves: List[EDCCurve] = [
        compute_edc(gen_sims, gen_q_total, sim_thr, name="total_score"),
        compute_edc(gen_sims, gen_q_norm, sim_thr, name="feature_norm"),
        compute_edc(gen_sims, gen_q_blur, sim_thr, name="1 - blur"),
        compute_edc(gen_sims, gen_q_occ, sim_thr, name="1 - max_occ"),
        random_baseline_edc(gen_sims, sim_thr),
        compute_edc(gen_sims, gen_sims, sim_thr, name="oracle"),
    ]

    det_recs = [r for r in cache.values() if r.detected]
    all_prealigned = bool(det_recs) and all(r.used_prealigned for r in det_recs)
    hard_points: List[HardGatePoint] = [
        compute_hard_gate_point(gen_sims, gen_pass_qual, sim_thr, name="YAML Quality Gate"),
    ]
    # Avoid plotting an identical overlapping Full Pipeline point when Stage 1 was bypassed on 112x112 inputs
    if not all_prealigned or gen_pass_full != gen_pass_qual:
        hard_points.append(
            compute_hard_gate_point(gen_sims, gen_pass_full, sim_thr, name="YAML Full Pipeline")
        )
    if compare_cfg is not None:
        hard_points.append(
            compute_hard_gate_point(gen_sims, gen_pass_cmp_qual, sim_thr, name=f"{compare_cfg[0]} Quality Gate")
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    plot_edc_curves(curves, hard_points, out_dir / "edc_curve.png")

    def _at(c: EDCCurve, frac: float) -> float:
        i = int(np.argmin(np.abs(c.discard_fractions - frac)))
        return float(c.fnmr[i])

    curve_rows = [
        {
            "measure": c.name,
            "fnmr_0": _at(c, 0.0),
            "fnmr_10": _at(c, 0.10),
            "fnmr_20": _at(c, 0.20),
            "pauc_norm": c.pauc_norm,
        }
        for c in curves
    ]
    with (out_dir / "edc_summary.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["measure", "fnmr_0", "fnmr_10", "fnmr_20", "pauc_norm"])
        writer.writeheader()
        writer.writerows(curve_rows)

    result = {
        "n_genuine": len(gen_sims),
        "n_impostor": len(imp_sims),
        "effective_fmr": eff_fmr,
        "sim_threshold": sim_thr,
        "prealigned_only": all_prealigned,
        "curves": curve_rows,
        "hard_points": hard_points,
    }
    return result, visual_pool


# ---------------------------------------------------------------------------
# Module 2B & 3: Real Accessories / Field Samples & YAML Threshold Calibration
# ---------------------------------------------------------------------------


def run_labeled_evaluation(
    samples: Sequence[LabeledSample],
    scorer: FaceScorer,
) -> Tuple[Dict[str, Any], List[Tuple[ScoreRecord, str]]]:
    """Evaluate labeled accept/reject photos and compute recommended YAML thresholds."""
    scored: List[Tuple[LabeledSample, ScoreRecord]] = []
    visual_pool: List[Tuple[ScoreRecord, str]] = []

    need_feat = hasattr(scorer, "cfg") and scorer.cfg.feature.min_feature_norm > 0.0
    for s in samples:
        rec = scorer.score_file(
            s.path,
            prealigned_112="auto",
            keep_image=True,
            keep_embedding=False,
            extract_feature=need_feat,
        )
        scored.append((s, rec))
        visual_pool.append((rec, s.category or ("good" if s.accept else "bad")))

    good_recs = [r for s, r in scored if s.accept and s.category != "eyeglasses_clear"]
    if not good_recs:
        good_recs = [r for s, r in scored if s.accept]

    all_accept = [r for s, r in scored if s.accept]
    all_reject = [r for s, r in scored if not s.accept]
    clear_glasses_recs = [r for s, r in scored if s.accept and s.category == "eyeglasses_clear"]

    # Per-category summary (e.g. good, eyeglasses_clear, sunglasses, mask, bad_blur, ...)
    by_cat: Dict[str, List[Tuple[LabeledSample, ScoreRecord]]] = {}
    for pair in scored:
        cat = pair[0].category or ("good" if pair[0].accept else "bad")
        by_cat.setdefault(cat, []).append(pair)

    cat_rows: List[Dict[str, Any]] = []
    for cat, items in sorted(by_cat.items()):
        should_pass = items[0][0].accept
        n_c = len(items)
        qual_pass = sum(1 for _, r in items if r.quality_ok)
        full_pass = sum(1 for _, r in items if r.pipeline_ok)
        cat_rows.append(
            {
                "category": cat,
                "expected": "PASS (放行)" if should_pass else "REJECT (拦截)",
                "n": n_c,
                "quality_pass_rate": qual_pass / max(n_c, 1),
                "quality_intercept_rate": 1.0 - (qual_pass / max(n_c, 1)),
                "full_pass_rate": full_pass / max(n_c, 1),
                "full_intercept_rate": 1.0 - (full_pass / max(n_c, 1)),
            }
        )

    # Component ROC-AUCs on real labeled subgroups vs good photos (no-glasses baseline for clean AUC)
    good_det = [r for r in good_recs if r.detected]
    aucs: Dict[str, float] = {}
    blur_bad = [r.blur for s, r in scored if not s.accept and s.reason == "blur" and r.detected]
    if blur_bad and good_det:
        aucs["blur_vs_good_auc"] = auc_score([r.blur for r in good_det], blur_bad)
    eye_bad = [r.occ_eye for s, r in scored if not s.accept and s.reason == "occ_eye" and r.detected]
    if eye_bad and good_det:
        aucs["occ_eye_vs_good_auc"] = auc_score([r.occ_eye for r in good_det], eye_bad)
    mouth_bad = [r.occ_mouth for s, r in scored if not s.accept and s.reason == "occ_mouth" and r.detected]
    if mouth_bad and good_det:
        aucs["occ_mouth_vs_good_auc"] = auc_score([r.occ_mouth for r in good_det], mouth_bad)
    light_bad = [abs(r.light - 0.5) for s, r in scored if not s.accept and s.reason == "light" and r.detected]
    if light_bad and good_det:
        aucs["light_vs_good_auc"] = auc_score([abs(r.light - 0.5) for r in good_det], light_bad)
    yy_bad = [r.yinyang for s, r in scored if not s.accept and s.reason == "yinyang" and r.detected]
    if yy_bad and good_det:
        aucs["yinyang_vs_good_auc"] = auc_score([r.yinyang for r in good_det], yy_bad)

    # Threshold recommendations at FRR = 1%, 2%, 5%:
    # Prefer geometry-OK accepted faces; if small public photos (e.g. CelebA 178x218) trigger
    # LOW_RES, still filter out extreme side-profiles / out-of-bound faces so background pixels
    # inside cheek ROIs do not corrupt max_yinyang / light calibration.
    def _pose_and_bound_ok(r: ScoreRecord) -> bool:
        if not (r.detected and r.pose_valid and r.in_safe_bound):
            return False
        if not hasattr(scorer, "cfg"):
            return True
        g = scorer.cfg.geometry
        return (
            (not np.isfinite(r.roll) or abs(r.roll) <= g.max_roll)
            and (not np.isfinite(r.yaw) or abs(r.yaw) <= g.max_yaw)
            and (not np.isfinite(r.pitch) or abs(r.pitch) <= g.max_pitch)
        )

    accept_geom_ok = [r for r in all_accept if r.detected and r.geom_code == ErrorCode.OK]
    accept_pose_ok = [r for r in all_accept if _pose_and_bound_ok(r)]
    if len(accept_geom_ok) >= 5:
        calib_pool = accept_geom_ok
    elif len(accept_pose_ok) >= 5:
        calib_pool = accept_pose_ok
    else:
        calib_pool = [r for r in all_accept if r.detected]

    good_geom_ok = [r for r in good_recs if r.detected and r.geom_code == ErrorCode.OK]
    good_pose_ok = [r for r in good_recs if _pose_and_bound_ok(r)]
    if len(good_geom_ok) >= 5:
        good_eye_pool = good_geom_ok
    elif len(good_pose_ok) >= 5:
        good_eye_pool = good_pose_ok
    else:
        good_eye_pool = good_det

    recommendations: Dict[str, Dict[str, float]] = {}
    if len(calib_pool) >= 5:
        for frr_label, frr_val in (("frr_1pct", 0.01), ("frr_2pct", 0.02), ("frr_5pct", 0.05)):
            min_l, max_l = two_sided_light_thresholds([r.light for r in calib_pool], frr_val)
            occ_eye_all = threshold_at_frr([r.occ_eye for r in calib_pool], frr_val, True)
            if clear_glasses_recs and good_eye_pool:
                # Respect clear prescription glasses up to 0.65 while preventing dark sunglasses
                # accidentally mixed into public CelebA Eyeglasses from blowing up the threshold.
                occ_eye_good = threshold_at_frr([r.occ_eye for r in good_eye_pool], frr_val, True)
                occ_eye_thr = max(0.35, occ_eye_good, min(0.65, occ_eye_all))
            else:
                occ_eye_thr = max(0.35, occ_eye_all)

            recommendations[frr_label] = {
                "max_blur": _ceil_3(threshold_at_frr([r.blur for r in calib_pool], frr_val, True)),
                "min_light": _floor_3(min_l),
                "max_light": _ceil_3(max_l),
                "max_occ_eye": _ceil_3(occ_eye_thr),
                "max_occ_mouth": _ceil_3(max(0.35, threshold_at_frr([r.occ_mouth for r in calib_pool], frr_val, True))),
                "max_yinyang": _ceil_3(threshold_at_frr([r.yinyang for r in calib_pool], frr_val, True)),
            }

    summary = {
        "n_total": len(scored),
        "n_accept": len(all_accept),
        "n_reject": len(all_reject),
        "good_quality_frr": (
            1.0 - sum(1 for r in all_accept if r.quality_ok) / len(all_accept) if all_accept else float("nan")
        ),
        "bad_quality_recall": (
            sum(1 for r in all_reject if not r.quality_ok) / len(all_reject) if all_reject else float("nan")
        ),
        "categories": cat_rows,
        "aucs": aucs,
        "recommendations": recommendations,
    }
    return summary, visual_pool


# ---------------------------------------------------------------------------
# Report writer
# ---------------------------------------------------------------------------


def _write_markdown_report(
    out_dir: Path,
    config_path: Path,
    clean_stats: Optional[Dict[str, int]],
    benign_rows: Optional[List[Dict[str, Any]]],
    sweep_rows: Optional[List[Dict[str, Any]]],
    edc_res: Optional[Dict[str, Any]],
    labeled_res: Optional[Dict[str, Any]],
    has_contact_sheet: bool,
) -> Path:
    lines: List[str] = [
        "# face-quality-lite 质量门控评测报告",
        "",
        f"- **评测配置**: `{config_path}`",
        "",
    ]

    # 1. Synthetic Physical Sweep
    if benign_rows is not None and sweep_rows is not None:
        lines.extend(
            [
                "## 一、跨库干净底图抗误杀 & 独立物理退化体检",
                "",
                f"- 底图准入统计（仅外部属性 + 几何尺寸/正脸姿态，未动用质量模型自筛）：`{clean_stats}`",
                "",
                "### 1.1 抗误杀检查（不该拒的正常干扰）",
                "",
                "| 测试项 | 样本数 | 拦截率（含漏检） | 误判 `BLURRY` | 检测漏检率 | `blur` 中位数 |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for b in benign_rows:
            lines.append(
                f"| {b['label_zh']} (`{b['name']}`) | {b['n']} | "
                f"**{b['quality_reject_rate'] * 100:.1f}%** | {b['blurry_trigger_rate'] * 100:.1f}% | "
                f"{b['det_miss_rate'] * 100:.1f}% | {b['blur_p50']:.3f} |"
            )

        lines.extend(
            [
                "",
                "### 1.2 独立物理退化分级响应（Level 0 → Level 4）",
                "",
                "| 物理退化项 | 目标分量 | L0 中位数 | L4 中位数 | L4 拦截率（含漏检） | L4 漏检率 | 单调性 Spearman | 区分度 AUC(L4 vs L0) |",
                "|---|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        by_suite: Dict[str, List[Dict[str, Any]]] = {}
        for r in sweep_rows:
            by_suite.setdefault(r["suite"], []).append(r)
        for s_name, entries in by_suite.items():
            e0, e_hi = entries[0], entries[-1]
            lines.append(
                f"| {e0['label_zh']} (`{s_name}`) | `{e0['target_metric']}` | "
                f"{e0['p50']:.3f} | {e_hi['p50']:.3f} | **{e_hi['quality_reject_rate'] * 100:.1f}%** | "
                f"{e_hi['det_miss_rate'] * 100:.1f}% | **{e0['spearman']:.3f}** | {e0['auc_max_vs_0']:.3f} |"
            )
        if (out_dir / "sweep_curves.png").exists():
            lines.extend(["", "![退化趋势曲线](sweep_curves.png)", ""])

    # 2. Recognition EDC
    if edc_res is not None:
        prealigned_note = (
            "（输入为 112×112 预对齐图，已跳过 Stage 1 检测/姿态门控，仅评估 Stage 2 质量门控）"
            if edc_res.get("prealigned_only")
            else ""
        )
        lines.extend(
            [
                "## 二、真人识别错误率实战（EDC 与硬门控工作点）",
                "",
                f"- 正样本对：`{edc_res['n_genuine']}`，负样本对：`{edc_res['n_impostor']}`，"
                f"固定误识率 `FMR={edc_res['effective_fmr']:.1e}` 对应相似度阈值 `{edc_res['sim_threshold']:.3f}`{prealigned_note}",
                "",
                "### 2.1 开启 YAML 硬门控前后的识别错误率（FNMR）对比",
                "",
                "| 门控策略 | 保留正样本对 | 丢弃比例 | 剩余识别错误率 (FNMR) |",
                "|---|---:|---:|---:|",
            ]
        )
        fnmr_0 = edc_res["curves"][0]["fnmr_0"]
        lines.append(f"| 不开质量门控（全量入库） | {edc_res['n_genuine']} | 0.0% | **{fnmr_0 * 100:.2f}%** |")
        for hp in edc_res["hard_points"]:
            fnmr_str = f"{hp.fnmr * 100:.2f}%" if np.isfinite(hp.fnmr) else "N/A (0对保留)"
            lines.append(
                f"| **{hp.name}** | {hp.kept_genuine} | {hp.discard_fraction * 100:.1f}% | **{fnmr_str}** |"
            )

        lines.extend(
            [
                "",
                "### 2.2 各质量指标排序效用对比（`pAUC_norm` 越小越好，`1.0` = 随机丢弃）",
                "",
                "| 排序指标 | FNMR@0% | FNMR@10%丢弃 | FNMR@20%丢弃 | `pAUC_norm (0-20%)` |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for c in edc_res["curves"]:
            pauc_str = f"{c['pauc_norm']:.3f}" if np.isfinite(c["pauc_norm"]) else "N/A"
            lines.append(
                f"| `{c['measure']}` | {c['fnmr_0'] * 100:.2f}% | {c['fnmr_10'] * 100:.2f}% | "
                f"{c['fnmr_20'] * 100:.2f}% | **{pauc_str}** |"
            )
        if (out_dir / "edc_curve.png").exists():
            lines.extend(["", "![识别错误率 EDC 曲线](edc_curve.png)", ""])

    # 3. Real Accessories & Custom Field Thresholds
    if labeled_res is not None:
        lines.extend(
            [
                "## 三、真人眼镜/口罩专项 & 标注样本阈值标定",
                "",
                f"- 样本总数：`{labeled_res['n_total']}`（应放行 `{labeled_res['n_accept']}` 张，应拦截 `{labeled_res['n_reject']}` 张）",
                f"- 整体质量门控：**好图误拒率 FRR = `{labeled_res['good_quality_frr'] * 100:.1f}%`**，"
                f"**坏图拦截率 = `{labeled_res['bad_quality_recall'] * 100:.1f}%`**",
                "",
                "| 子类别 | 期望结果 | 样本数 | 质量门控放行率 | 质量门控拦截率 | 全链路拦截率 |",
                "|---|---|---:|---:|---:|---:|",
            ]
        )
        for row in labeled_res["categories"]:
            lines.append(
                f"| `{row['category']}` | {row['expected']} | {row['n']} | "
                f"{row['quality_pass_rate'] * 100:.1f}% | **{row['quality_intercept_rate'] * 100:.1f}%** | "
                f"{row['full_intercept_rate'] * 100:.1f}% |"
            )

        if labeled_res["aucs"]:
            auc_items = ", ".join(f"`{k}` = **{v:.3f}**" for k, v in labeled_res["aucs"].items())
            lines.extend(["", f"- 真人子项区分度 AUC：{auc_items}"])

        recs = labeled_res["recommendations"]
        if recs:
            lines.extend(
                [
                    "",
                    "### 基于实测好图分布的 YAML 阈值建议（按单项好图误拒 FRR 目标）",
                    "",
                    "| 目标单项 FRR | `max_blur` | `min_light` | `max_light` | `max_occ_eye` | `max_occ_mouth` | `max_yinyang` |",
                    "|---|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for key, lbl in (("frr_1pct", "≤ 1%"), ("frr_2pct", "≤ 2% (推荐)"), ("frr_5pct", "≤ 5%")):
                if key in recs:
                    rv = recs[key]
                    lines.append(
                        f"| {lbl} | {rv['max_blur']:.3f} | {rv['min_light']:.3f} | {rv['max_light']:.3f} | "
                        f"{rv['max_occ_eye']:.3f} | {rv['max_occ_mouth']:.3f} | {rv['max_yinyang']:.3f} |"
                    )
        if "frr_2pct" in recs:
            r2 = recs["frr_2pct"]
            lines.extend(
                [
                    "",
                    "```yaml",
                    "quality:",
                    f"  max_blur: {r2['max_blur']}",
                    f"  min_light: {r2['min_light']}",
                    f"  max_light: {r2['max_light']}",
                    f"  max_occ_eye: {r2['max_occ_eye']}",
                    f"  max_occ_mouth: {r2['max_occ_mouth']}",
                    f"  max_yinyang: {r2['max_yinyang']}",
                    "```",
                    "",
                ]
            )

    if has_contact_sheet:
        lines.extend(
            [
                "## 四、实拍拦截 vs 踩线放行 肉眼抽检拼图",
                "",
                "![抽检九宫格拼图](contact_sheet.jpg)",
                "",
            ]
        )

    report_path = out_dir / "eval_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run face-quality-lite streamlined evaluation suite")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/strict_stream.yaml")
    parser.add_argument(
        "--compare-config",
        type=Path,
        default=None,
        help="Optional second config (e.g. configs/loose_static.yaml) to compare on EDC plot",
    )
    parser.add_argument("--eval-root", type=Path, default=REPO_ROOT / "data/eval")
    parser.add_argument("--clean-dir", type=Path, default=None, help="Clean base portrait dir for physical sweep")
    parser.add_argument("--max-clean", type=int, default=300)
    parser.add_argument("--freeze-landmarks", action="store_true")
    parser.add_argument("--pairs-dir", type=Path, default=None, help="XQLFW / LFW / identity folder for EDC")
    parser.add_argument("--pairs-file", type=Path, default=None)
    parser.add_argument("--max-pairs", type=int, default=0)
    parser.add_argument("--prealigned-112", choices=["auto", "yes", "no"], default="auto")
    parser.add_argument("--target-fmr", type=float, default=1e-3)
    parser.add_argument(
        "--degrade-probe",
        type=float,
        default=0.0,
        help="Optional fraction [0,1] of probe images in pairs to degrade synthetically",
    )
    parser.add_argument("--labeled-dir", type=Path, default=None, help="Folder with good/ and bad*/ subfolders")
    parser.add_argument("--labeled-csv", type=Path, default=None, help="Optional path,accept[,reason] CSV")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs/eval_report")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    # Auto-discover standard folders under --eval-root when no explicit paths are provided
    explicit_any = any(x is not None for x in (args.clean_dir, args.pairs_dir, args.labeled_dir, args.labeled_csv))
    clean_dir = args.clean_dir
    pairs_dir = args.pairs_dir
    labeled_dir = args.labeled_dir
    if not explicit_any:
        if (args.eval_root / "celebahq_clean").exists():
            clean_dir = args.eval_root / "celebahq_clean"
        if (args.eval_root / "xqlfw").exists():
            pairs_dir = args.eval_root / "xqlfw"
        if (args.eval_root / "real_attrs").exists():
            labeled_dir = args.eval_root / "real_attrs"

    if not any([clean_dir, pairs_dir, labeled_dir, args.labeled_csv]):
        parser.error(
            "No evaluation data found. Run `python3 tools/download_eval_data.py` first, "
            "or pass --clean-dir / --pairs-dir / --labeled-dir."
        )

    need_arcface = pairs_dir is not None
    scorer = FaceScorer.from_config_file(args.config, load_arcface=need_arcface)
    compare_cfg = (
        (args.compare_config.stem, PipelineConfig.from_file(args.compare_config))
        if args.compare_config is not None and args.compare_config.exists()
        else None
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    clean_stats: Optional[Dict[str, int]] = None
    benign_rows: Optional[List[Dict[str, Any]]] = None
    sweep_rows: Optional[List[Dict[str, Any]]] = None
    edc_res: Optional[Dict[str, Any]] = None
    labeled_res: Optional[Dict[str, Any]] = None

    real_visuals: List[Tuple[ScoreRecord, str]] = []
    synth_visuals: List[Tuple[ScoreRecord, str]] = []

    if clean_dir is not None and clean_dir.exists():
        print(f"[1/3] Selecting non-circular clean gallery from {clean_dir} ...", flush=True)
        clean_items, clean_stats = select_clean_gallery(clean_dir, scorer, max_images=args.max_clean)
        print(f"      Selected {len(clean_items)} geometry-valid portraits: {clean_stats}", flush=True)
        if clean_items:
            print("[1/3] Running benign controls & 9 physical degradation sweeps ...", flush=True)
            benign_rows, sweep_rows, synth_visuals = run_physical_sweep(
                clean_items,
                scorer,
                out_dir=args.out_dir,
                freeze_landmarks=args.freeze_landmarks,
                seed=args.seed,
            )

    if pairs_dir is not None and pairs_dir.exists():
        print(f"[2/3] Loading verification pairs from {pairs_dir} ...", flush=True)
        pairs = load_verification_pairs(pairs_dir, pairs_file=args.pairs_file, max_pairs=args.max_pairs, seed=args.seed)
        print(f"      Loaded {len(pairs)} verification pairs. Scoring & computing EDC ...", flush=True)
        if pairs:
            edc_res, pair_visuals = run_edc_evaluation(
                pairs,
                scorer,
                out_dir=args.out_dir,
                prealigned_112=args.prealigned_112,
                target_fmr=args.target_fmr,
                degrade_probe_prob=args.degrade_probe,
                compare_cfg=compare_cfg,
                seed=args.seed,
            )
            real_visuals.extend(pair_visuals)

    labeled_samples: List[LabeledSample] = []
    if labeled_dir is not None and labeled_dir.exists():
        labeled_samples.extend(load_labeled_folder(labeled_dir))
    if args.labeled_csv is not None and args.labeled_csv.exists():
        labeled_samples.extend(load_labeled_csv(args.labeled_csv))

    if labeled_samples:
        print(f"[3/3] Evaluating {len(labeled_samples)} labeled real/field photos ...", flush=True)
        labeled_res, lbl_visuals = run_labeled_evaluation(labeled_samples, scorer)
        # Prioritize labeled photos at the front of the contact sheet
        real_visuals = lbl_visuals + real_visuals

    chosen_visuals = real_visuals if real_visuals else synth_visuals
    sheet_path = render_contact_sheet(chosen_visuals, args.out_dir / "contact_sheet.jpg")

    report_path = _write_markdown_report(
        out_dir=args.out_dir,
        config_path=args.config,
        clean_stats=clean_stats,
        benign_rows=benign_rows,
        sweep_rows=sweep_rows,
        edc_res=edc_res,
        labeled_res=labeled_res,
        has_contact_sheet=(sheet_path is not None),
    )
    print(f"\nEvaluation complete! Report written to: {report_path}")
    if sheet_path is not None:
        print(f"Visual inspection contact sheet:        {sheet_path}")


if __name__ == "__main__":
    main()
