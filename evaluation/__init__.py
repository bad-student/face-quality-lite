"""Streamlined evaluation toolkit for face-quality-lite.

Provides:
    - metrics: Pure-NumPy ROC-AUC, Spearman, FRR threshold solver, ISO tie-averaged EDC.
    - scorer: Non-early-exiting FaceScorer mirroring FacePipeline hard gates.
    - physical_degradations: Held-out IOD-scaled full-image physical degradations & benign controls.
    - datasets: Non-circular clean gallery selector, LFW/XQLFW pairs loader, folder/CSV label loader.
    - visualizer: OpenCV visual contact sheet + Matplotlib EDC & severity sweep plots.
"""

from .metrics import (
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
from .scorer import FaceScorer, ScoreRecord

__all__ = [
    "EDCCurve",
    "FaceScorer",
    "HardGatePoint",
    "ScoreRecord",
    "auc_score",
    "compute_edc",
    "compute_hard_gate_point",
    "describe",
    "random_baseline_edc",
    "similarity_threshold_at_fmr",
    "spearman",
    "threshold_at_frr",
    "two_sided_light_thresholds",
]
