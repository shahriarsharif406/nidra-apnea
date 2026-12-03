"""Minute-level metrics, calibration, agreement statistics. Pure functions of arrays (no pandas)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, cohen_kappa_score, roc_auc_score, roc_curve


def youden_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """Threshold maximising sensitivity + specificity - 1 over unique p values (sklearn roc_curve);
    ties -> the smallest such threshold. Clipped to [0.01, 0.99].

    Clinical reason: Youden's J weighs missed apnea minutes and false alarms equally, a neutral default for a
    screening aid; it is chosen on training-side (inner out-of-fold) predictions only.
    """
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    if len(np.unique(y)) < 2:
        return 0.5
    return float(np.clip(youden_cut(y, p), 0.01, 0.99))


def youden_cut(y: np.ndarray, score: np.ndarray) -> float:
    """Unclipped Youden cut-off for scores on any scale (used by the B1 rule); ties -> smallest cut."""
    fpr, tpr, thr = roc_curve(y, score)
    j = tpr - fpr
    finite = np.isfinite(thr)  # roc_curve's first threshold is +inf (predict nothing)
    cands = thr[finite][np.isclose(j[finite], j[finite].max())]
    return float(cands.min())


def ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    """Expected calibration error, equal-width bins on [0,1], weighted by bin count."""
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    if len(y) == 0:
        return float("nan")
    idx = np.minimum((p * n_bins).astype(int), n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            total += m.sum() * abs(p[m].mean() - y[m].mean())
    return float(total / len(y))


def reliability_bins(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> dict[str, list]:
    """{"bin_lo", "bin_hi", "mean_pred", "frac_pos", "count"} — empty bins included with null means."""
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    idx = np.minimum((p * n_bins).astype(int), n_bins - 1)
    out: dict[str, list] = {"bin_lo": [], "bin_hi": [], "mean_pred": [], "frac_pos": [], "count": []}
    for b in range(n_bins):
        m = idx == b
        out["bin_lo"].append(b / n_bins)
        out["bin_hi"].append((b + 1) / n_bins)
        out["count"].append(int(m.sum()))
        out["mean_pred"].append(float(p[m].mean()) if m.any() else None)
        out["frac_pos"].append(float(y[m].mean()) if m.any() else None)
    return out


def minute_metrics(y: np.ndarray, p: np.ndarray, threshold: float | np.ndarray, abstain: np.ndarray | None = None,
                   abstain_policy: str = "exclude") -> dict[str, float]:
    """Metrics at ``threshold``. Rows with y == -1 are always dropped.
    abstain_policy "exclude": drop abstained rows. "as_negative": abstained rows predicted 0 and p := 0 for
    ranking metrics. Returns {n, n_pos, prevalence, coverage, accuracy, sensitivity, specificity, ppv, npv,
    auroc, auprc, brier, ece}; undefined -> NaN (e.g. one class only).

    ``coverage`` = share of labelled minutes that were not abstained (before the policy is applied).
    ``threshold`` may be one number or one value per row (pooled out-of-fold predictions, where every fold has
    its own threshold learned on its own training part).
    """
    if abstain_policy not in ("exclude", "as_negative"):
        raise ValueError(f"abstain_policy must be 'exclude' or 'as_negative', got {abstain_policy!r}")
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    thr = np.broadcast_to(np.asarray(threshold, dtype=float), y.shape)
    ab = np.zeros(len(y), dtype=bool) if abstain is None else np.asarray(abstain, dtype=bool)
    lab = y >= 0
    y, p, ab, thr = y[lab], p[lab], ab[lab], thr[lab]
    coverage = float((~ab).mean()) if len(y) else float("nan")
    if abstain_policy == "exclude":
        y, p, thr = y[~ab], p[~ab], thr[~ab]
        pred = p >= thr
    else:
        p = np.where(ab, 0.0, p)
        pred = (p >= thr) & ~ab
    nan = float("nan")
    n, n_pos = len(y), int((y == 1).sum())
    tp, tn = int((pred & (y == 1)).sum()), int((~pred & (y == 0)).sum())
    fp, fn = int((pred & (y == 0)).sum()), int((~pred & (y == 1)).sum())
    two_classes = 0 < n_pos < n

    def ratio(a: int, b: int) -> float:
        return a / b if b else nan

    return {
        "n": float(n), "n_pos": float(n_pos), "prevalence": ratio(n_pos, n), "coverage": coverage,
        "accuracy": ratio(tp + tn, n), "sensitivity": ratio(tp, tp + fn), "specificity": ratio(tn, tn + fp),
        "ppv": ratio(tp, tp + fp), "npv": ratio(tn, tn + fn),
        "auroc": float(roc_auc_score(y, p)) if two_classes else nan,
        "auprc": float(average_precision_score(y, p)) if two_classes else nan,
        "brier": float(np.mean((p - y) ** 2)) if n else nan,
        "ece": ece(y, p) if n else nan,
    }


def weighted_kappa(a: np.ndarray, b: np.ndarray, n_classes: int = 4, weights: str = "linear") -> float:
    """Cohen's kappa with linear weights (sklearn.metrics.cohen_kappa_score(labels=range(n_classes)))."""
    a, b = np.asarray(a), np.asarray(b)
    if len(a) == 0:
        return float("nan")
    k = cohen_kappa_score(a, b, labels=list(range(n_classes)), weights=weights)
    return float(k)


def risk_coverage(y: np.ndarray, p: np.ndarray, threshold: float, sqi: np.ndarray,
                  sqi_grid: np.ndarray | None = None) -> dict[str, list[float]]:
    """For each SQI cut c in grid (default 0..1 step 0.05): coverage = mean(sqi >= c), error = 1 - accuracy on
    covered rows. Descriptive only (the abstain threshold is fixed a priori)."""
    grid = np.arange(0.0, 1.0001, 0.05) if sqi_grid is None else np.asarray(sqi_grid, dtype=float)
    y, p, sqi = np.asarray(y), np.asarray(p, dtype=float), np.asarray(sqi, dtype=float)
    lab = y >= 0
    y, p, sqi = y[lab], p[lab], sqi[lab]
    cov, err = [], []
    for c in grid:
        covered = sqi >= c
        cov.append(float(covered.mean()) if len(y) else float("nan"))
        if covered.any():
            err.append(float(1.0 - np.mean((p[covered] >= threshold) == (y[covered] == 1))))
        else:
            err.append(float("nan"))
    return {"sqi_cut": [float(c) for c in grid], "coverage": cov, "error": err}
