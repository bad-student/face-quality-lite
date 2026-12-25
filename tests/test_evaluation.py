"""Unit tests for the evaluation package (metrics, physical degradations, datasets, scorer, visualizer).

Requires NO external downloaded model weights (reuses programmatic mock ONNX builders).
"""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))
if str(REPO_ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "tests"))

from face_pipeline import ErrorCode, FacePipeline, PipelineConfig  # noqa: E402
from face_pipeline.geometry_align import K_ARCFACE_DST  # noqa: E402
from test_pipeline_ort import (  # noqa: E402
    _build_mock_arcface_onnx,
    _build_mock_blurlight_onnx,
    _build_mock_yunet_12head_onnx,
)

from evaluation.datasets import (  # noqa: E402
    LabeledSample,
    _classify_folder_name,
    build_pairs_from_identity_folders,
    load_labeled_csv,
    load_labeled_folder,
    load_verification_pairs,
    parse_lfw_pairs_txt,
    select_clean_gallery,
)
from evaluation.metrics import (  # noqa: E402
    auc_score,
    compute_edc,
    compute_hard_gate_point,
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
from tools import download_eval_data, run_eval  # noqa: E402


def _make_textured_portrait_bgr(size: int = 320) -> tuple[np.ndarray, np.ndarray]:
    """Create a skin-toned textured canvas with eyes, mouth, and high-frequency detail."""
    ycrcb = np.zeros((size, size, 3), dtype=np.uint8)
    yy, xx = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
    fine_pattern = ((xx // 3 + yy // 3) % 2) * 28
    ycrcb[:, :, 0] = np.clip(138 + fine_pattern, 0, 255).astype(np.uint8)
    ycrcb[:, :, 1] = 152
    ycrcb[:, :, 2] = 108
    bgr = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
    # Scale standard 5 landmarks from 112 -> centered ~150px face in 320x320
    landmarks = ((K_ARCFACE_DST - 56.0) * 1.45 + (size * 0.5)).astype(np.float32)
    # Draw distinct dark irises & lips so periocular / mouth occlusions alter true facial features
    for pt in (landmarks[0], landmarks[1]):
        cv2.circle(bgr, (int(pt[0]), int(pt[1])), 12, (28, 28, 32), -1)
    cv2.line(
        bgr,
        (int(landmarks[3, 0]), int(landmarks[3, 1])),
        (int(landmarks[4, 0]), int(landmarks[4, 1])),
        (65, 55, 165),
        10,
    )
    return bgr, landmarks


class TestEvalMetrics(unittest.TestCase):
    def test_auc_and_spearman_with_ties_and_nans(self) -> None:
        self.assertAlmostEqual(auc_score([0.1, 0.2, 0.3], [0.7, 0.8, 0.9]), 1.0)
        self.assertAlmostEqual(auc_score([0.7, 0.8], [0.1, 0.2]), 0.0)
        self.assertAlmostEqual(auc_score([0.5, 0.5], [0.5, 0.5]), 0.5)
        self.assertAlmostEqual(auc_score([0.1, float("nan")], [0.9]), 1.0)

        self.assertAlmostEqual(spearman([1, 2, 3, 4, 5], [10, 20, 30, 40, 50]), 1.0)
        self.assertAlmostEqual(spearman([1, 2, 3, 4, 5], [50, 40, 30, 20, 10]), -1.0)
        self.assertTrue(np.isnan(spearman([1, 1, 1, 1], [1, 2, 3, 4])))

    def test_frr_and_fmr_threshold_calibration(self) -> None:
        good = np.linspace(0.01, 0.30, 100)
        thr_2pct = threshold_at_frr(good, target_frr=0.02, higher_is_bad=True)
        self.assertLessEqual(float(np.mean(good > thr_2pct)), 0.02 + 1e-9)

        lights = np.linspace(0.22, 0.80, 100)
        min_l, max_l = two_sided_light_thresholds(lights, target_frr=0.04)
        frr_light = float(np.mean((lights < min_l) | (lights > max_l)))
        self.assertLessEqual(frr_light, 0.04 + 1e-9)

        imp = np.array([0.1, 0.2, 0.3, 0.4, 0.4, 0.4, 0.5], dtype=np.float64)
        sim_thr = similarity_threshold_at_fmr(imp, target_fmr=0.20)  # floor(0.2*7) = 1 allowed
        self.assertLessEqual(int(np.sum(imp >= sim_thr)), 1)

        # Float boundary regression: (1.0 / 49) * 49 == 0.9999999999999999 must still allow k=1
        imp49 = np.linspace(0.01, 0.49, 49)
        thr49 = similarity_threshold_at_fmr(imp49, target_fmr=1.0 / 49)
        self.assertEqual(int(np.sum(imp49 >= thr49)), 1)
        self.assertAlmostEqual(thr49, 0.49)

    def test_edc_tie_invariance_and_oracle(self) -> None:
        # Cluster all errors at the front to ensure constant quality still gives flat FNMR
        sims = np.array([0.1, 0.2, 0.25, 0.3] + [0.85] * 16, dtype=np.float64)
        thr = 0.50
        const_q = np.ones_like(sims) * 0.42
        edc_const = compute_edc(sims, const_q, threshold=thr, name="const")
        edc_rand = random_baseline_edc(sims, threshold=thr)
        np.testing.assert_allclose(edc_const.fnmr, 0.20, atol=1e-9)
        np.testing.assert_allclose(edc_const.fnmr, edc_rand.fnmr, atol=1e-9)
        self.assertAlmostEqual(edc_const.pauc_norm, 1.0, places=6)

        edc_oracle = compute_edc(sims, sims, threshold=thr, name="oracle")
        # Once >=20% (all 4 error pairs) are discarded, oracle FNMR must reach 0.0
        idx_25 = int(np.argmin(np.abs(edc_oracle.discard_fractions - 0.25)))
        self.assertAlmostEqual(float(edc_oracle.fnmr[idx_25]), 0.0, places=6)
        self.assertLess(edc_oracle.pauc_norm, 0.6)

        hp = compute_hard_gate_point(sims, sims >= 0.30, threshold=thr, name="gate")
        self.assertAlmostEqual(hp.discard_fraction, 3.0 / 20.0)
        self.assertAlmostEqual(hp.fnmr, 1.0 / 17.0)


class TestPhysicalDegradations(unittest.TestCase):
    def setUp(self) -> None:
        self.bgr, self.lm = _make_textured_portrait_bgr(320)

    def test_benign_controls_and_level0_identity(self) -> None:
        rng = np.random.default_rng(7)
        for case in BENIGN_CONTROLS:
            out = case.fn(self.bgr, self.lm, case.param, rng)
            self.assertEqual(out.shape, self.bgr.shape)
            self.assertEqual(out.dtype, np.uint8)
            if case.name == "clean":
                np.testing.assert_array_equal(out, self.bgr)

        for suite in PHYSICAL_SUITES:
            out0 = suite.fn(self.bgr, self.lm, suite.levels[0], rng)
            np.testing.assert_array_equal(out0, self.bgr, err_msg=f"Level 0 modified pixels in {suite.name}")
            out_hi = suite.fn(self.bgr, self.lm, suite.levels[-1], rng)
            self.assertEqual(out_hi.shape, self.bgr.shape)
            self.assertEqual(out_hi.dtype, np.uint8)
            face_diff = np.abs(
                out_hi[80:250, 80:240].astype(np.float32) - self.bgr[80:250, 80:240].astype(np.float32)
            )
            self.assertGreater(float(np.mean(face_diff)), 2.5, msg=suite.name)
            self.assertGreater(float(np.max(face_diff)), 25.0, msg=suite.name)

    def test_physical_monotonic_image_properties(self) -> None:
        rng = np.random.default_rng(99)
        suite_map = {s.name: s for s in PHYSICAL_SUITES}

        # Defocus disk must monotonically lower high-frequency Laplacian energy
        lap_vars = []
        for lv in suite_map["defocus_disk"].levels:
            im = suite_map["defocus_disk"].fn(self.bgr, self.lm, lv, rng)
            gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float64)
            lap_vars.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))
        self.assertEqual(lap_vars, sorted(lap_vars, reverse=True))

        # Low-light ISP must monotonically lower mean luminance; overexposure must raise it
        low_means = [float(suite_map["low_light_isp"].fn(self.bgr, self.lm, lv, rng).mean()) for lv in suite_map["low_light_isp"].levels]
        self.assertEqual(low_means, sorted(low_means, reverse=True))

        hi_means = [float(suite_map["overexposure_clip"].fn(self.bgr, self.lm, lv, rng).mean()) for lv in suite_map["overexposure_clip"].levels]
        self.assertEqual(hi_means, sorted(hi_means))

        # Camera shake must meaningfully lower high-frequency Laplacian energy at higher levels
        shake_l0 = float(cv2.Laplacian(cv2.cvtColor(self.bgr, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
        shake_l1 = float(
            cv2.Laplacian(
                cv2.cvtColor(suite_map["camera_shake"].fn(self.bgr, self.lm, suite_map["camera_shake"].levels[1], np.random.default_rng(11)), cv2.COLOR_BGR2GRAY),
                cv2.CV_64F,
            ).var()
        )
        shake_l4 = float(
            cv2.Laplacian(
                cv2.cvtColor(suite_map["camera_shake"].fn(self.bgr, self.lm, suite_map["camera_shake"].levels[-1], np.random.default_rng(11)), cv2.COLOR_BGR2GRAY),
                cv2.CV_64F,
            ).var()
        )
        self.assertLess(shake_l4, shake_l1 * 0.45)
        self.assertLess(shake_l1, shake_l0)

        # Skin hand eye occlusion must progress smoothly across L0..L4 (L1 does not cover right eye)
        re_x, re_y = int(round(float(self.lm[1, 0]))), int(round(float(self.lm[1, 1])))
        l1_hand = suite_map["skin_hand_eye"].fn(self.bgr, self.lm, suite_map["skin_hand_eye"].levels[1], rng)
        l4_hand = suite_map["skin_hand_eye"].fn(self.bgr, self.lm, suite_map["skin_hand_eye"].levels[-1], rng)
        re_diff_l1 = float(np.mean(np.abs(l1_hand[re_y - 6 : re_y + 6, re_x - 6 : re_x + 6].astype(np.float32) - self.bgr[re_y - 6 : re_y + 6, re_x - 6 : re_x + 6].astype(np.float32))))
        re_diff_l4 = float(np.mean(np.abs(l4_hand[re_y - 6 : re_y + 6, re_x - 6 : re_x + 6].astype(np.float32) - self.bgr[re_y - 6 : re_y + 6, re_x - 6 : re_x + 6].astype(np.float32))))
        self.assertLess(re_diff_l1, 5.0)
        self.assertGreater(re_diff_l4, 25.0)

        self.assertAlmostEqual(extract_severity_score(suite_map["low_light_isp"], 0.15), 0.35)
        self.assertAlmostEqual(extract_severity_score(suite_map["overexposure_clip"], 0.85), 0.35)


class TestDatasetsScorerAndVisualizer(unittest.TestCase):
    def test_datasets_scorer_parity_and_visuals(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            bgr, lm = _make_textured_portrait_bgr(320)

            yunet_p = tdir / "yunet.onnx"
            bl_p = tdir / "bl.onnx"
            arc_p = tdir / "arc.onnx"
            _build_mock_yunet_12head_onnx(yunet_p, [(160.0, 160.0, 140.0, 165.0, 0.92, lm)])
            # blur=0.45 triggers BLURRY (> 0.35 default max_blur)
            _build_mock_blurlight_onnx(bl_p, (0.45, 0.50, 0.05, 0.04))
            _build_mock_arcface_onnx(arc_p, target_norm=22.0, dim=256)

            cfg = PipelineConfig.from_dict(
                {
                    "models": {"yunet": str(yunet_p), "blurlight": str(bl_p), "arcface": str(arc_p)},
                    "quality": {"max_blur": 0.35},
                }
            )
            pipe = FacePipeline(cfg)
            scorer = FaceScorer(cfg)

            res_pipe = pipe.process_image(bgr)
            rec_score = scorer.score_image(bgr, keep_image=True, keep_embedding=True)
            self.assertEqual(res_pipe.code, ErrorCode.BLURRY)
            self.assertEqual(rec_score.pipeline_code, ErrorCode.BLURRY)
            self.assertEqual(rec_score.geom_code, ErrorCode.OK)
            self.assertIsNotNone(rec_score.embedding)  # scorer did NOT early-exit before Stage 3!
            self.assertAlmostEqual(rec_score.feature_norm, 22.0, places=3)

            # Non-circular clean gallery selection must KEEP blurry image when geom_code == OK
            clean_dir = tdir / "clean_src"
            clean_dir.mkdir()
            cv2.imwrite(str(clean_dir / "a.jpg"), bgr)
            cv2.imwrite(str(clean_dir / "b.jpg"), bgr)
            (clean_dir / "attributes.csv").write_text(
                "filename,Blurry,Eyeglasses,Wearing_Hat\na.jpg,0,0,0\nb.jpg,0,1,0\n",
                encoding="utf-8",
            )
            items, stats = select_clean_gallery(clean_dir, scorer, max_images=10)
            self.assertEqual(len(items), 1)
            self.assertEqual(items[0].path.name, "a.jpg")
            self.assertEqual(stats["filtered_external_attr"], 1)
            # Confirms Stage 2 BLURRY was NOT filtered out during gallery selection
            self.assertEqual(items[0].baseline_record.quality_code, ErrorCode.BLURRY)

            # Labeled folder & CSV parsing
            lbl_root = tdir / "labeled"
            for sub in ("good", "eyeglasses_clear", "sunglasses", "with_mask", "bad_blur"):
                (lbl_root / sub).mkdir(parents=True)
                cv2.imwrite(str(lbl_root / sub / "1.jpg"), bgr)
            samples = load_labeled_folder(lbl_root)
            by_cat = {s.category: s for s in samples}
            self.assertTrue(by_cat["good"].accept)
            self.assertTrue(by_cat["eyeglasses_clear"].accept)
            self.assertFalse(by_cat["sunglasses"].accept)
            self.assertEqual(by_cat["sunglasses"].reason, "occ_eye")
            self.assertEqual(by_cat["mask"].reason, "occ_mouth")
            self.assertEqual(by_cat["bad_blur"].reason, "blur")

            csv_p = tdir / "labels.csv"
            csv_p.write_text(f"path,accept,reason\n{lbl_root / 'good/1.jpg'},1,\n", encoding="utf-8")
            self.assertEqual(len(load_labeled_csv(csv_p)), 1)

            # LFW pairs.txt & identity folder builder
            lfw_dir = tdir / "lfw"
            for person in ("Alice", "Bob"):
                (lfw_dir / person).mkdir(parents=True)
                cv2.imwrite(str(lfw_dir / person / f"{person}_0001.jpg"), bgr)
                cv2.imwrite(str(lfw_dir / person / f"{person}_0002.jpg"), bgr)
            pairs_txt = lfw_dir / "pairs.txt"
            pairs_txt.write_text("1\t1\nAlice\t1\t2\nAlice\t1\tBob\t2\n", encoding="utf-8")
            parsed_pairs = parse_lfw_pairs_txt(lfw_dir, pairs_txt)
            self.assertEqual(len(parsed_pairs), 2)
            self.assertTrue(parsed_pairs[0].is_same)
            self.assertFalse(parsed_pairs[1].is_same)

            auto_pairs = build_pairs_from_identity_folders(lfw_dir, max_pairs=10)
            self.assertTrue(any(p.is_same for p in auto_pairs))
            self.assertTrue(any(not p.is_same for p in auto_pairs))

            # Visualizer smoke check
            rec_ok = scorer.score_aligned_112(cv2.cvtColor(bgr[:112, :112], cv2.COLOR_BGR2RGB), keep_image=True)
            sheet = render_contact_sheet([(rec_score, "blur"), (rec_ok, "aligned")], tdir / "sheet.jpg")
            self.assertIsNotNone(sheet)
            self.assertTrue((tdir / "sheet.jpg").exists())

            edc_c = random_baseline_edc([0.2, 0.8, 0.9], threshold=0.5)
            hp = compute_hard_gate_point([0.2, 0.8, 0.9], [False, True, True], threshold=0.5, name="gate")
            plot_edc_curves([edc_c], [hp], tdir / "edc.png")
            plot_sweep_curves(
                {"defocus": [{"level_idx": 0, "p10": 0.1, "p50": 0.2, "p90": 0.3, "quality_reject_rate": 0.0}]},
                tdir / "sweep.png",
            )
            self.assertTrue((tdir / "edc.png").exists())
            self.assertTrue((tdir / "sweep.png").exists())

    def test_folder_classification_negation_and_nested_paths(self) -> None:
        self.assertEqual(_classify_folder_name(("without_mask",)), (True, "", "good"))
        self.assertEqual(_classify_folder_name(("no_mask",)), (True, "", "good"))
        self.assertEqual(_classify_folder_name(("good_light",)), (True, "", "good"))
        self.assertEqual(_classify_folder_name(("normal_light",)), (True, "", "good"))
        self.assertEqual(_classify_folder_name(("mask_dataset", "without_mask")), (True, "", "good"))
        self.assertEqual(_classify_folder_name(("mask_dataset", "with_mask")), (False, "occ_mouth", "mask"))
        self.assertEqual(_classify_folder_name(("sunglasses", "cam1")), (False, "occ_eye", "sunglasses"))
        self.assertEqual(_classify_folder_name(("eyeglasses_clear",)), (True, "", "eyeglasses_clear"))
        self.assertEqual(_classify_folder_name(("bad_light",)), (False, "light", "bad_light"))

    def test_xqlfw_macosx_ignore_and_symmetric_impostor_dedup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            bgr, _ = _make_textured_portrait_bgr(112)
            # Simulate zip archive containing both __MACOSX/ and nested xqlfw_aligned_112/
            (tdir / "__MACOSX" / "xqlfw_aligned_112").mkdir(parents=True)
            nested = tdir / "xqlfw_aligned_112"
            for person in ("Alice", "Bob"):
                (nested / person).mkdir(parents=True)
                cv2.imwrite(str(nested / person / f"{person}_0001.jpg"), bgr)
                cv2.imwrite(str(nested / person / f"{person}_0002.jpg"), bgr)
            (tdir / "xqlfw_pairs.txt").write_text("1\t1\nAlice\t1\t2\nAlice\t1\tBob\t2\n", encoding="utf-8")

            loaded = load_verification_pairs(tdir)
            self.assertEqual(len(loaded), 2)

            # Symmetric impostor dedup: with 2 persons x 1 image each, at most 1 unordered impostor pair
            id_dir = tdir / "ids"
            for person in ("P1", "P2"):
                (id_dir / person).mkdir(parents=True)
                cv2.imwrite(str(id_dir / person / "1.jpg"), bgr)
                cv2.imwrite(str(id_dir / person / "2.jpg"), bgr)
            pairs = build_pairs_from_identity_folders(id_dir, max_pairs=20, seed=1)
            imp_keys = [tuple(sorted((str(p.path_a), str(p.path_b)))) for p in pairs if not p.is_same]
            self.assertEqual(len(imp_keys), len(set(imp_keys)))

    def test_download_resume_mask_schema_and_zip_slip(self) -> None:
        from PIL import Image

        # 1. Verify ClassLabel metadata resolves 0 == with_mask instead of assuming 1
        info_json = json.dumps(
            {"dataset_info": {"features": {"label": {"names": ["with_mask", "without_mask"]}}}}
        ).encode("utf-8")
        with mock.patch.object(download_eval_data, "_http_get_bytes", return_value=info_json):
            col, ids, names = download_eval_data._resolve_hf_mask_label_ids("Kai1014/facemask-kaggle")
        self.assertEqual(col, "label")
        self.assertEqual(ids, {0})
        self.assertIn("with_mask", names)

        # 2. Verify resume does not double-count already downloaded files in download_real_attrs
        buf = io.BytesIO()
        Image.new("RGB", (64, 64), (128, 128, 128)).save(buf, format="PNG")
        png_bytes = buf.getvalue()

        fake_celeba = [
            {"image": {"bytes": png_bytes}, "Blurry": 0, "Eyeglasses": 0, "Wearing_Hat": 0}
            for _ in range(4)
        ] + [
            {"image": {"bytes": png_bytes}, "Blurry": 0, "Eyeglasses": 1, "Wearing_Hat": 0}
            for _ in range(4)
        ] + [
            {"image": {"bytes": png_bytes}, "Blurry": 1, "Eyeglasses": 0, "Wearing_Hat": 0}
            for _ in range(4)
        ]
        # Masks: alternating 0 (with_mask) and 1 (without_mask)
        fake_masks = [
            {"image": {"bytes": png_bytes}, "label": i % 2}
            for i in range(10)
        ]

        def _fake_iter(dataset: str, **kwargs):
            if "celeba" in dataset:
                return iter(fake_celeba)
            if "human_parsing" in dataset:
                return iter([])
            if "facemask" in dataset:
                return iter(fake_masks)
            return iter([])

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            # Pre-create 2 of 4 files in good/ and with_mask/ to simulate interrupted download
            (out_dir / "real_attrs" / "good").mkdir(parents=True)
            (out_dir / "real_attrs" / "with_mask").mkdir(parents=True)
            (out_dir / "real_attrs" / "good" / "celeba_good_00000.jpg").write_bytes(png_bytes)
            (out_dir / "real_attrs" / "good" / "celeba_good_00001.jpg").write_bytes(png_bytes)
            (out_dir / "real_attrs" / "with_mask" / "real_mask_00000.jpg").write_bytes(png_bytes)
            (out_dir / "real_attrs" / "with_mask" / "real_mask_00002.jpg").write_bytes(png_bytes)

            with (
                mock.patch.object(download_eval_data, "_iter_hf_rows", side_effect=_fake_iter),
                mock.patch.object(
                    download_eval_data,
                    "_resolve_hf_mask_label_ids",
                    return_value=("label", {0}, {"with_mask"}),
                ),
            ):
                download_eval_data.download_real_attrs(out_dir, per_group=4)

            self.assertEqual(len(list((out_dir / "real_attrs" / "good").glob("*.jpg"))), 4)
            self.assertEqual(len(list((out_dir / "real_attrs" / "eyeglasses_clear").glob("*.jpg"))), 4)
            self.assertEqual(len(list((out_dir / "real_attrs" / "bad_blur").glob("*.jpg"))), 4)
            self.assertEqual(len(list((out_dir / "real_attrs" / "with_mask").glob("*.jpg"))), 4)
            # Confirm only label=0 (even indices 0,2,4,6) were saved, never label=1
            mask_names = sorted(p.name for p in (out_dir / "real_attrs" / "with_mask").glob("*.jpg"))
            self.assertEqual(
                mask_names,
                ["real_mask_00000.jpg", "real_mask_00002.jpg", "real_mask_00004.jpg", "real_mask_00006.jpg"],
            )

            # 3. Verify Zip Slip protection
            bad_zip = out_dir / "evil.zip"
            with zipfile.ZipFile(bad_zip, "w") as zf:
                zf.writestr("../escape.txt", "boom")
            with self.assertRaises(RuntimeError):
                download_eval_data._safe_extract_zip(bad_zip, out_dir / "extract")

    def test_calibration_clear_glasses_and_cross_config_geom_checks(self) -> None:
        # Verify _check_record_against_config catches in_safe_bound=False even if geom_code was LOW_RES
        cfg_loose = PipelineConfig.from_dict({"detect": {"min_face_width": 80.0, "min_face_height": 80.0}})
        rec_oob = ScoreRecord(
            detected=True,
            pipeline_code=ErrorCode.LOW_RES,
            geom_code=ErrorCode.LOW_RES,
            quality_code=ErrorCode.OK,
            det_score=0.95,
            face_width=95.0,
            face_height=95.0,
            roll=0.0,
            yaw=0.0,
            pitch=0.0,
            pose_valid=True,
            in_safe_bound=False,
            blur=0.1,
            light=0.5,
            occ_eye=0.05,
            occ_mouth=0.05,
            yinyang=0.05,
            feature_norm=20.0,
        )
        qual_ok, full_ok = run_eval._check_record_against_config(rec_oob, cfg_loose)
        self.assertTrue(qual_ok)
        self.assertFalse(full_ok)

        # Verify run_labeled_evaluation includes eyeglasses_clear when calibrating max_occ_eye
        # and uses conservative rounding so empirical FRR <= target_frr.
        fake_records = {}
        samples = []
        for i in range(8):
            p = Path(f"/fake/good_{i}.jpg")
            samples.append(LabeledSample(path=p, accept=True, reason="", category="good"))
            fake_records[str(p)] = ScoreRecord(
                detected=True,
                pipeline_code=ErrorCode.OK,
                geom_code=ErrorCode.OK,
                quality_code=ErrorCode.OK,
                blur=0.10 + 0.0014 * i,
                light=0.50,
                occ_eye=0.05,
                occ_mouth=0.04,
                yinyang=0.06,
                total_score=0.9,
            )
        for i in range(4):
            p = Path(f"/fake/glass_{i}.jpg")
            samples.append(LabeledSample(path=p, accept=True, reason="", category="eyeglasses_clear"))
            fake_records[str(p)] = ScoreRecord(
                detected=True,
                pipeline_code=ErrorCode.OK,
                geom_code=ErrorCode.OK,
                quality_code=ErrorCode.OK,
                blur=0.10,
                light=0.50,
                occ_eye=0.42,
                occ_mouth=0.04,
                yinyang=0.06,
                total_score=0.85,
            )

        class _FakeScorer:
            def score_file(self, path, **kwargs):
                return fake_records[str(path)]

        summary, _ = run_eval.run_labeled_evaluation(samples, _FakeScorer())  # type: ignore[arg-type]
        r2 = summary["recommendations"]["frr_2pct"]
        self.assertGreaterEqual(r2["max_occ_eye"], 0.42)
        # Conservative ceil rounding keeps max_blur >= max good blur (0.1098 -> 0.110)
        self.assertGreaterEqual(r2["max_blur"], 0.1098)


if __name__ == "__main__":
    unittest.main()
