"""Reference AHI (UCDDB), apnea-minute index, AMI->AHI mapping, Bland-Altman, severity agreement
(EVAL_PROTOCOL §3, §7, §8)."""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats

from nidra.data.types import SLEEP_STAGES, RespEvent
from nidra.eval.metrics import weighted_kappa

SEVERITY_EDGES = (5.0, 15.0, 30.0)          # events/h; classes: 0 normal <5, 1 mild 5-<15, 2 moderate 15-<30, 3 severe >=30
SEVERITY_NAMES = ["normal", "mild", "moderate", "severe"]


def severity_class(ahi: float | np.ndarray) -> int | np.ndarray:
    """Map AHI to 0..3 with left-closed bins: 5.0 -> 1, 15.0 -> 2, 30.0 -> 3. NaN -> -1."""
    arr = np.asarray(ahi, dtype=float)
    cls = np.digitize(arr, SEVERITY_EDGES, right=False)  # bins[i-1] <= x < bins[i]
    cls = np.where(np.isfinite(arr), cls, -1)
    return int(cls) if cls.ndim == 0 else cls


def events_to_minute_labels(events: list[RespEvent], n_minutes: int) -> np.ndarray:
    """int8 per minute: 1 if any event with counts_for_ahi overlaps [60m, 60m+60) by > 0 s, else 0."""
    labels = np.zeros(n_minutes, dtype=np.int8)
    for ev in events:
        if not ev.counts_for_ahi or ev.duration_s <= 0:
            continue
        start, end = ev.onset_s, ev.onset_s + ev.duration_s
        first = int(np.floor(start / 60.0))
        last = int(np.ceil(end / 60.0)) - 1  # exclusive end: an event ending exactly on a boundary stays in the earlier minute
        first, last = max(first, 0), min(last, n_minutes - 1)
        if first <= last:
            labels[first:last + 1] = 1
    return labels


def reference_ahi(events: list[RespEvent], stages: np.ndarray, epoch_s: float = 30.0,
                  sleep_only_events: bool = False) -> dict[str, float]:
    """{"ahi", "n_events", "tst_h", "n_epochs_unknown"}. TST = count(stages in SLEEP_STAGES) * epoch_s / 3600.
    sleep_only_events=True counts only events whose onset epoch is a sleep stage (sensitivity analysis).
    tst_h == 0 -> ahi NaN."""
    stages = np.asarray(stages)
    is_sleep = np.isin(stages, SLEEP_STAGES)
    tst_h = float(is_sleep.sum()) * epoch_s / 3600.0
    n_events = 0
    for ev in events:
        if not ev.counts_for_ahi:
            continue
        if sleep_only_events:
            epoch = int(ev.onset_s // epoch_s)
            if not (0 <= epoch < len(stages) and is_sleep[epoch]):
                continue
        n_events += 1
    return {"ahi": n_events / tst_h if tst_h > 0 else float("nan"), "n_events": float(n_events),
            "tst_h": tst_h, "n_epochs_unknown": float((stages == -1).sum())}


def estimate_ami(p: np.ndarray, threshold: float | np.ndarray, abstain: np.ndarray) -> dict[str, float]:
    """Apnea-minute index over non-abstained minutes: {"ami", "n_pred_apnea_min", "analysable_h", "coverage"}.
    analysable_h == 0 -> ami NaN."""
    keep = ~np.asarray(abstain, dtype=bool)
    analysable_h = float(keep.sum()) / 60.0
    thr = np.broadcast_to(np.asarray(threshold, dtype=float), np.shape(p))  # one threshold or one per minute
    n_pred = int((np.asarray(p)[keep] >= thr[keep]).sum())
    return {"ami": n_pred / analysable_h if analysable_h > 0 else float("nan"),
            "n_pred_apnea_min": float(n_pred), "analysable_h": analysable_h,
            "coverage": float(keep.mean()) if len(keep) else float("nan")}


def reference_ami(labels: np.ndarray) -> float:
    """Apnea-ECG reference: (# label==1 minutes) / (# labelled minutes / 60)."""
    labels = np.asarray(labels)
    n_labelled = int((labels >= 0).sum())
    return float((labels == 1).sum()) / (n_labelled / 60.0) if n_labelled else float("nan")


def fit_ami_to_ahi(ami: np.ndarray, ahi: np.ndarray) -> tuple[float, float]:
    """Ordinary least squares ahi = a*ami + b (np.polyfit deg 1) on finite pairs; needs >= 5 pairs else
    returns (1.0, 0.0) and the caller records mapping source "identity"."""
    ami, ahi = np.asarray(ami, dtype=float), np.asarray(ahi, dtype=float)
    ok = np.isfinite(ami) & np.isfinite(ahi)
    if ok.sum() < 5 or np.ptp(ami[ok]) == 0:
        return 1.0, 0.0
    a, b = np.polyfit(ami[ok], ahi[ok], 1)
    return float(a), float(b)


def bland_altman(est: np.ndarray, ref: np.ndarray) -> dict[str, float]:
    """{"bias", "sd", "loa_lo", "loa_hi", "prop_bias_slope", "prop_bias_p", "n"} with diff = est - ref and
    proportional bias = linregress(mean(est,ref), diff)."""
    est, ref = np.asarray(est, dtype=float), np.asarray(ref, dtype=float)
    ok = np.isfinite(est) & np.isfinite(ref)
    est, ref = est[ok], ref[ok]
    n = int(ok.sum())
    nan = float("nan")
    if n < 3:
        return {"bias": nan, "sd": nan, "loa_lo": nan, "loa_hi": nan, "prop_bias_slope": nan,
                "prop_bias_p": nan, "n": n}
    diff = est - ref
    bias, sd = float(diff.mean()), float(diff.std(ddof=1))
    mean_pair = (est + ref) / 2.0
    if np.ptp(mean_pair) == 0:
        slope, pval = nan, nan
    else:
        res = stats.linregress(mean_pair, diff)
        slope, pval = float(res.slope), float(res.pvalue)
    return {"bias": bias, "sd": sd, "loa_lo": bias - 1.96 * sd, "loa_hi": bias + 1.96 * sd,
            "prop_bias_slope": slope, "prop_bias_p": pval, "n": n}


def _binary_agreement(est_pos: np.ndarray, ref_pos: np.ndarray) -> dict[str, float]:
    tp = int((est_pos & ref_pos).sum())
    fn = int((~est_pos & ref_pos).sum())
    fp = int((est_pos & ~ref_pos).sum())
    tn = int((~est_pos & ~ref_pos).sum())
    return {"tp": tp, "fn": fn, "fp": fp, "tn": tn,
            "sensitivity": tp / (tp + fn) if tp + fn else float("nan"),
            "specificity": tn / (tn + fp) if tn + fp else float("nan")}


def severity_agreement(est: np.ndarray, ref: np.ndarray) -> dict[str, Any]:
    """{"confusion": 4x4 list (rows = reference class, cols = estimated), "kappa_linear",
    "at15": {"tp","fn","fp","tn","sensitivity","specificity"}, "at5": {...}, "exact_agreement"}."""
    est, ref = np.asarray(est, dtype=float), np.asarray(ref, dtype=float)
    ok = np.isfinite(est) & np.isfinite(ref)
    est, ref = est[ok], ref[ok]
    ce, cr = severity_class(est), severity_class(ref)
    confusion = np.zeros((4, 4), dtype=int)
    for r, e in zip(cr, ce):
        confusion[r, e] += 1
    return {"confusion": confusion.tolist(),
            "kappa_linear": weighted_kappa(cr, ce) if len(cr) else float("nan"),
            "at15": _binary_agreement(est >= 15.0, ref >= 15.0),
            "at5": _binary_agreement(est >= 5.0, ref >= 5.0),
            "exact_agreement": float((ce == cr).mean()) if len(cr) else float("nan")}
