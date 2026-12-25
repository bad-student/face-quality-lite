"""Visualizations for evaluation: OpenCV contact sheet + Matplotlib EDC & sweep charts."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .metrics import EDCCurve, HardGatePoint
from .scorer import ScoreRecord


def _draw_tile(rec: ScoreRecord, tag: str, is_rejected: bool, tile_w: int = 180) -> np.ndarray:
    """Render one 180x218 BGR inspection card with aligned face + score telemetry."""
    face_sz = 148
    pad = (tile_w - face_sz) // 2
    tile_h = face_sz + 70
    card = np.full((tile_h, tile_w, 3), (34, 36, 40), dtype=np.uint8)

    if rec.aligned_rgb_112 is not None:
        bgr = cv2.cvtColor(rec.aligned_rgb_112, cv2.COLOR_RGB2BGR)
        thumb = cv2.resize(bgr, (face_sz, face_sz), interpolation=cv2.INTER_CUBIC)
    else:
        thumb = np.full((face_sz, face_sz, 3), (75, 75, 80), dtype=np.uint8)
        cv2.putText(thumb, "NO FACE", (24, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (180, 180, 220), 2, cv2.LINE_AA)

    card[8 : 8 + face_sz, pad : pad + face_sz] = thumb
    border_color = (56, 68, 225) if is_rejected else (82, 185, 78)  # BGR red vs green
    cv2.rectangle(card, (pad - 2, 6), (pad + face_sz + 1, 9 + face_sz), border_color, 2)

    header = f"{rec.pipeline_code.value}"[:18]
    if tag:
        header = f"{header} [{tag[:8]}]"
    cv2.putText(card, header[:22], (8, face_sz + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.38, border_color, 1, cv2.LINE_AA)

    if rec.detected:
        ln1 = f"blr={rec.blur:.2f} lgt={rec.light:.2f} yy={rec.yinyang:.2f}"
        ln2 = f"eye={rec.occ_eye:.2f} mth={rec.occ_mouth:.2f} S={rec.total_score:.2f}"
    else:
        ln1 = Path(rec.source_path).name[:22]
        ln2 = "detector missed"
    cv2.putText(card, ln1, (8, face_sz + 43), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (225, 228, 232), 1, cv2.LINE_AA)
    cv2.putText(card, ln2, (8, face_sz + 60), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (185, 192, 200), 1, cv2.LINE_AA)
    return card


def render_contact_sheet(
    tagged_records: Sequence[Tuple[ScoreRecord, str]],
    out_path: Path,
    cols: int = 6,
    max_rows_per_section: int = 2,
) -> Optional[Path]:
    """Create a side-by-side / stacked visual inspection grid of Rejected vs Borderline-Accepted faces."""
    usable = [(r, t) for r, t in tagged_records if r.aligned_rgb_112 is not None or not r.detected]
    if not usable:
        return None

    rejected = [(r, t) for r, t in usable if not r.pipeline_ok]
    accepted = [(r, t) for r, t in usable if r.pipeline_ok]

    max_items = cols * max_rows_per_section

    # Diversify rejected samples across distinct ErrorCodes so every gate is represented
    by_code: Dict[str, List[Tuple[ScoreRecord, str]]] = {}
    for r, t in rejected:
        by_code.setdefault(r.pipeline_code.value, []).append((r, t))
    picked_rej: List[Tuple[ScoreRecord, str]] = []
    round_idx = 0
    while len(picked_rej) < max_items and any(len(v) > round_idx for v in by_code.values()):
        for code in sorted(by_code.keys()):
            if round_idx < len(by_code[code]) and len(picked_rej) < max_items:
                picked_rej.append(by_code[code][round_idx])
        round_idx += 1

    # Sort accepted samples by lowest total_score first (borderline passes most informative to inspect)
    accepted_sorted = sorted(
        accepted,
        key=lambda x: x[0].total_score if np.isfinite(x[0].total_score) else 1.0,
    )
    picked_acc = accepted_sorted[:max_items]

    tile_w = 180
    sample_tile = _draw_tile(usable[0][0], "", False, tile_w=tile_w)
    tile_h = sample_tile.shape[0]
    sheet_w = cols * tile_w + 24

    def _build_section(items: List[Tuple[ScoreRecord, str]], title: str, is_rej: bool) -> np.ndarray:
        banner_h = 36
        if not items:
            sec = np.full((banner_h + 36, sheet_w, 3), (24, 26, 30), dtype=np.uint8)
            cv2.putText(sec, f"{title} (0 samples)", (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (200, 205, 212), 1, cv2.LINE_AA)
            return sec
        rows = int(np.ceil(len(items) / cols))
        sec = np.full((banner_h + rows * tile_h + 12, sheet_w, 3), (24, 26, 30), dtype=np.uint8)
        title_color = (90, 110, 245) if is_rej else (105, 215, 105)
        cv2.putText(sec, title, (14, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.60, title_color, 2, cv2.LINE_AA)
        for idx, (rec, tag) in enumerate(items):
            r_i, c_i = divmod(idx, cols)
            y0 = banner_h + r_i * tile_h
            x0 = 12 + c_i * tile_w
            sec[y0 : y0 + tile_h, x0 : x0 + tile_w] = _draw_tile(rec, tag, is_rej, tile_w=tile_w)
        return sec

    sec_rej = _build_section(picked_rej, "REJECTED SAMPLES (Gate Intercepted)", is_rej=True)
    sec_acc = _build_section(picked_acc, "BORDERLINE ACCEPTED SAMPLES (Lowest Passing Scores)", is_rej=False)
    divider = np.full((6, sheet_w, 3), (60, 64, 72), dtype=np.uint8)
    canvas = np.vstack([sec_rej, divider, sec_acc])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    return out_path


_WARNED_NO_MATPLOTLIB = False


def _get_plt() -> Any:
    global _WARNED_NO_MATPLOTLIB
    if "MPLCONFIGDIR" not in os.environ:
        os.environ["MPLCONFIGDIR"] = os.path.join(tempfile.gettempdir(), "mpl_face_quality_lite")
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        return plt
    except ImportError:
        if not _WARNED_NO_MATPLOTLIB:
            _WARNED_NO_MATPLOTLIB = True
            print(
                "[visualizer] Warning: matplotlib is not installed; skipping PNG chart generation. "
                "Install with `pip install matplotlib` (or `pip install -e '.[eval]'`)."
            )
        raise


def plot_edc_curves(
    curves: Sequence[EDCCurve],
    hard_points: Sequence[HardGatePoint],
    out_path: Path,
) -> Optional[Path]:
    try:
        plt = _get_plt()
    except ImportError:
        return None

    fig, ax = plt.subplots(figsize=(7.6, 5.0), dpi=140)
    styles = {
        "total_score": ("#1f77b4", "-", 2.3),
        "feature_norm": ("#ff7f0e", "-.", 1.9),
        "1 - blur": ("#2ca02c", "--", 1.5),
        "1 - max_occ": ("#9467bd", "--", 1.5),
        "random_baseline": ("#888888", ":", 1.5),
        "oracle": ("#bbbbbb", "--", 1.2),
    }
    for c in curves:
        color, ls, lw = styles.get(c.name, (None, "-", 1.5))
        lbl = f"{c.name} (pAUC_norm={c.pauc_norm:.3f})" if np.isfinite(c.pauc_norm) else c.name
        ax.plot(c.discard_fractions * 100.0, c.fnmr * 100.0, linestyle=ls, linewidth=lw, color=color, label=lbl)

    markers = ["*", "D", "s", "^"]
    m_colors = ["#d62728", "#e377c2", "#17becf", "#bcbd22"]
    for idx, hp in enumerate(hard_points):
        if not np.isfinite(hp.fnmr):
            continue
        ax.scatter(
            [hp.discard_fraction * 100.0],
            [hp.fnmr * 100.0],
            s=130 if idx == 0 else 85,
            marker=markers[idx % len(markers)],
            color=m_colors[idx % len(m_colors)],
            zorder=6,
            label=f"{hp.name} ({hp.discard_fraction * 100:.1f}% disc -> {hp.fnmr * 100:.2f}% FNMR)",
        )

    ax.set_xlabel("Discarded Lowest-Quality Pairs (%)")
    ax.set_ylabel("Remaining Recognition Error FNMR (%)")
    ax.set_title("EDC: Does Quality Gating Reduce Face Recognition Errors?")
    ax.grid(True, alpha=0.28)
    ax.legend(fontsize=8.5, loc="upper right")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_sweep_curves(
    suite_rows: Dict[str, List[Dict[str, float]]],
    out_path: Path,
) -> Optional[Path]:
    if not suite_rows:
        return None
    try:
        plt = _get_plt()
    except ImportError:
        return None

    names = list(suite_rows.keys())
    cols = min(3, len(names))
    rows = int(np.ceil(len(names) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.2 * rows), dpi=135, squeeze=False)

    for idx, name in enumerate(names):
        r_i, c_i = divmod(idx, cols)
        ax = axes[r_i][c_i]
        entries = suite_rows[name]
        xs = [e["level_idx"] for e in entries]
        p50 = [e["p50"] for e in entries]
        p10 = [e["p10"] for e in entries]
        p90 = [e["p90"] for e in entries]
        rej = [e["quality_reject_rate"] * 100.0 for e in entries]

        ax.plot(xs, p50, marker="o", color="#1f77b4", linewidth=2.0, label="Target metric (p50)")
        ax.fill_between(xs, p10, p90, color="#1f77b4", alpha=0.18)
        ax.set_ylim(-0.03, 1.05)
        ax.set_xticks(xs)
        ax.set_xlabel("Severity Level")
        ax.set_ylabel("Metric Score")
        ax.set_title(name, fontsize=9.5)
        ax.grid(True, alpha=0.25)

        ax2 = ax.twinx()
        ax2.plot(xs, rej, marker="s", linestyle="--", color="#d62728", linewidth=1.5, label="Reject %")
        ax2.set_ylim(-3, 105)
        if c_i == cols - 1:
            ax2.set_ylabel("Quality Reject (%)", color="#d62728", fontsize=8.5)

    for idx in range(len(names), rows * cols):
        r_i, c_i = divmod(idx, cols)
        axes[r_i][c_i].axis("off")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path
