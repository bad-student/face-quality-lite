"""Pure-NumPy evaluation metrics: ROC-AUC, Spearman, FRR threshold calibration, and ISO EDC."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


def _rankdata(x: np.ndarray) -> np.ndarray:
    """1-based average ranks with tie handling (matches scipy.stats.rankdata)."""
    arr = np.asarray(x, dtype=np.float64)
    order = np.argsort(arr, kind="mergesort")
    xs = arr[order]
    ranks = np.empty(len(arr), dtype=np.float64)
    i = 0
    n = len(arr)
    while i < n:
        j = i
        while j + 1 < n and xs[j + 1] == xs[i]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def auc_score(neg_scores: Sequence[float], pos_scores: Sequence[float]) -> float:
    """ROC-AUC = P(pos > neg) + 0.5 * P(pos == neg). Higher score => more positive (worse quality)."""
    neg = np.asarray([v for v in neg_scores if np.isfinite(v)], dtype=np.float64)
    pos = np.asarray([v for v in pos_scores if np.isfinite(v)], dtype=np.float64)
    if len(neg) == 0 or len(pos) == 0:
        return float("nan")
    ranks = _rankdata(np.concatenate([neg, pos]))
    r_pos = ranks[len(neg) :].sum()
    u = r_pos - len(pos) * (len(pos) + 1) / 2.0
    return float(u / (len(pos) * len(neg)))


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    """Spearman rank correlation coefficient (NaN-safe)."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(xa) & np.isfinite(ya)
    if int(ok.sum()) < 3:
        return float("nan")
    rx = _rankdata(xa[ok])
    ry = _rankdata(ya[ok])
    if rx.std() < 1e-12 or ry.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def describe(values: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray([v for v in values if np.isfinite(v)], dtype=np.float64)
    if len(arr) == 0:
        return {
            "n": 0,
            "mean": float("nan"),
            "p10": float("nan"),
            "p50": float("nan"),
            "p90": float("nan"),
        }
    p10, p50, p90 = np.percentile(arr, [10, 50, 90])
    return {
        "n": int(len(arr)),
        "mean": float(arr.mean()),
        "p10": float(p10),
        "p50": float(p50),
        "p90": float(p90),
    }


def threshold_at_frr(
    good_scores: Sequence[float],
    target_frr: float,
    higher_is_bad: bool = True,
) -> float:
    """Compute gate threshold achieving <= target_frr false-rejection rate on good samples.

    Matches FacePipeline strict inequality gates:
        - higher_is_bad=True:  reject when score > thr  (e.g. max_blur, max_occ_eye)
        - higher_is_bad=False: reject when score < thr  (e.g. min_feature_norm)
    """
    arr = np.sort(np.asarray([v for v in good_scores if np.isfinite(v)], dtype=np.float64))
    if len(arr) == 0:
        return float("nan")
    allowed = min(max(int(np.floor(float(target_frr) * len(arr))), 0), len(arr) - 1)
    if higher_is_bad:
        return float(arr[len(arr) - 1 - allowed])
    return float(arr[allowed])


def two_sided_light_thresholds(
    good_lights: Sequence[float],
    target_frr: float,
) -> Tuple[float, float]:
    """Compute (min_light, max_light) splitting target_frr across dark and bright tails."""
    arr = np.sort(np.asarray([v for v in good_lights if np.isfinite(v)], dtype=np.float64))
    if len(arr) == 0:
        return float("nan"), float("nan")
    half_allowed = min(max(int(np.floor(0.5 * float(target_frr) * len(arr))), 0), (len(arr) - 1) // 2)
    # Pipeline rejects strictly when light < min_light or light > max_light
    min_light = float(min(arr[half_allowed], 0.45))
    max_light = float(max(arr[len(arr) - 1 - half_allowed], 0.55))
    return min_light, max_light


# ---------------------------------------------------------------------------
# EDC (Error-vs-Discard Characteristic) & Hard-Gate Operating Points
# ---------------------------------------------------------------------------


@dataclass
class EDCCurve:
    name: str
    discard_fractions: np.ndarray
    fnmr: np.ndarray
    pauc: float        # Raw area under EDC in [0, pauc_limit]
    pauc_norm: float   # Normalized by (FNMR@0 * pauc_limit); 1.0 == random discard


@dataclass
class HardGatePoint:
    name: str
    discard_fraction: float
    fnmr: float
    total_genuine: int
    kept_genuine: int


def similarity_threshold_at_fmr(impostor_sims: Sequence[float], target_fmr: float = 1e-3) -> float:
    """Find cosine similarity threshold t so P(impostor_sim >= t) <= target_fmr."""
    imp = np.sort(np.asarray([v for v in impostor_sims if np.isfinite(v)], dtype=np.float64))
    if len(imp) == 0:
        raise ValueError("Cannot calibrate FMR threshold without impostor pairs.")
    k = int(np.floor(float(target_fmr) * len(imp) + 1e-12))
    if k <= 0:
        return float(np.nextafter(imp[-1], np.inf))
    if k >= len(imp):
        return float(imp[0])
    # Ensure strictly at most k impostors have sim >= thr even when values tie
    cand = float(imp[len(imp) - k])
    if int(np.sum(imp >= cand)) <= k:
        return cand
    return float(np.nextafter(cand, np.inf))


def _integrate_pauc(fr: np.ndarray, fnmr: np.ndarray, pauc_limit: float) -> Tuple[float, float]:
    mask = fr <= pauc_limit + 1e-12
    xs, ys = fr[mask], fnmr[mask]
    if len(xs) < 2 or not np.all(np.isfinite(ys)):
        return float("nan"), float("nan")
    pauc = float(np.sum(0.5 * (ys[1:] + ys[:-1]) * np.diff(xs)))
    base = float(ys[0]) * float(xs[-1] - xs[0])
    pauc_norm = float(pauc / base) if base > 1e-12 else float("nan")
    return pauc, pauc_norm


def compute_edc(
    genuine_sims: Sequence[float],
    genuine_pair_quality: Sequence[float],
    threshold: float,
    name: str = "total_score",
    discard_fractions: Optional[Sequence[float]] = None,
    pauc_limit: float = 0.20,
) -> EDCCurve:
    """ISO/IEC 29794-5 tie-averaged Error-vs-Discard Characteristic curve.

    Higher quality = better. Discards lowest-quality pairs first; ties at the discard
    boundary contribute their exact expected error fraction so constant quality vectors
    yield a flat horizontal line regardless of input ordering.
    """
    sims = np.asarray(genuine_sims, dtype=np.float64)
    q = np.asarray(genuine_pair_quality, dtype=np.float64)
    if len(sims) != len(q) or len(sims) == 0:
        raise ValueError("genuine_sims and genuine_pair_quality must have matching non-zero length.")

    q_clean = np.where(np.isfinite(q), q, -np.inf)
    errors = np.where(np.isfinite(sims), (sims < threshold).astype(np.float64), 1.0)

    if discard_fractions is None:
        discard_fractions = np.linspace(0.0, 0.50, 51)
    fr = np.asarray(discard_fractions, dtype=np.float64)

    order = np.argsort(q_clean, kind="mergesort")
    q_sorted = q_clean[order]
    err_sorted = errors[order]
    n = len(sims)

    fnmr = np.empty_like(fr)
    for idx, f in enumerate(fr):
        k = min(max(int(round(float(f) * n)), 0), n - 1)
        remain = n - k
        if k == 0:
            fnmr[idx] = float(err_sorted.sum() / n)
            continue

        q_cut = q_sorted[k - 1]
        strictly_above = q_sorted > q_cut
        tied = q_sorted == q_cut
        n_above = int(strictly_above.sum())
        n_tied = int(tied.sum())
        n_tied_kept = remain - n_above  # how many tied samples stay undiscarded
        err_above = float(err_sorted[strictly_above].sum())
        err_tied_mean = float(err_sorted[tied].mean()) if n_tied > 0 else 0.0
        expected_remaining_err = err_above + n_tied_kept * err_tied_mean
        fnmr[idx] = expected_remaining_err / remain

    pauc, pauc_norm = _integrate_pauc(fr, fnmr, pauc_limit)
    return EDCCurve(name=name, discard_fractions=fr, fnmr=fnmr, pauc=pauc, pauc_norm=pauc_norm)


def random_baseline_edc(
    genuine_sims: Sequence[float],
    threshold: float,
    discard_fractions: Optional[Sequence[float]] = None,
    pauc_limit: float = 0.20,
) -> EDCCurve:
    """Analytical expectation of random discarding (constant FNMR = FNMR@0%)."""
    sims = np.asarray(genuine_sims, dtype=np.float64)
    errors = np.where(np.isfinite(sims), (sims < threshold).astype(np.float64), 1.0)
    if discard_fractions is None:
        discard_fractions = np.linspace(0.0, 0.50, 51)
    fr = np.asarray(discard_fractions, dtype=np.float64)
    fnmr = np.full_like(fr, float(errors.mean()))
    pauc, pauc_norm = _integrate_pauc(fr, fnmr, pauc_limit)
    return EDCCurve(name="random_baseline", discard_fractions=fr, fnmr=fnmr, pauc=pauc, pauc_norm=pauc_norm)


def compute_hard_gate_point(
    genuine_sims: Sequence[float],
    pair_passed: Sequence[bool],
    threshold: float,
    name: str,
) -> HardGatePoint:
    """Compute actual (discard_rate, remaining_FNMR) achieved by a binary pipeline gate."""
    sims = np.asarray(genuine_sims, dtype=np.float64)
    passed = np.asarray(pair_passed, dtype=bool)
    n = len(sims)
    kept = int(passed.sum())
    discard_frac = float(1.0 - kept / max(n, 1))
    if kept == 0:
        fnmr = float("nan")
    else:
        kept_sims = sims[passed]
        fnmr = float(np.mean(np.where(np.isfinite(kept_sims), kept_sims < threshold, True)))
    return HardGatePoint(
        name=name,
        discard_fraction=discard_frac,
        fnmr=fnmr,
        total_genuine=n,
        kept_genuine=kept,
    )
