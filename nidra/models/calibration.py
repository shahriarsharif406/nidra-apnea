"""Calibrated model = base model fit on all training rows + isotonic map + threshold, both learned from
INNER grouped out-of-fold predictions on the training rows only (EVAL_PROTOCOL §5)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
from sklearn.base import ClassifierMixin
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score

from nidra.eval.metrics import youden_threshold
from nidra.eval.splits import inner_group_folds


@dataclass
class CalibratedModel:
    """base: fitted on all training rows. iso: IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
    fit on inner OOF raw scores. threshold: Youden-optimal on inner OOF *calibrated* probabilities.
    inner_oof_auroc: diagnostic only."""
    base: ClassifierMixin
    iso: IsotonicRegression | None
    threshold: float
    inner_oof_auroc: float

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Calibrated P(apnea minute), 1-D array."""
        raw = self.base.predict_proba(X)[:, 1]
        return self.iso.predict(raw) if self.iso is not None else raw


def fit_calibrated(factory: Callable[[], ClassifierMixin], X: np.ndarray, y: np.ndarray, groups: np.ndarray,
                   cfg: dict[str, Any], seed: int) -> CalibratedModel:
    """1) inner GroupKFold(cfg["eval"]["inner_folds"]) with seeded group permutation -> OOF raw scores;
    2) iso fit on OOF (skip if cfg["calibration"]["method"] == "none");
    3) threshold = youden_threshold(y, iso(OOF));
    4) base = factory().fit(X, y).
    Only rows with label in {0,1} are used here; callers drop abstained rows first (run_cv does).
    If fewer than 2 distinct groups -> ValueError (L1 passes record-level groups for the inner split; that is
    fine because L1 is the leaky protocol by design and its inner loop is documented as such)."""
    X, y, groups = np.asarray(X, dtype=float), np.asarray(y), np.asarray(groups)
    use = np.isin(y, (0, 1))
    X, y, groups = X[use], y[use].astype(int), groups[use]
    oof = np.empty(len(y))
    for tr, te in inner_group_folds(groups, cfg["eval"]["inner_folds"], seed):
        if len(np.unique(y[tr])) < 2:  # degenerate inner training part: predict its prevalence
            oof[te] = float(y[tr].mean())
            continue
        oof[te] = factory().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    iso = None
    if cfg["calibration"]["method"] == "isotonic" and len(np.unique(y)) == 2:
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(oof, y)
    calibrated = iso.predict(oof) if iso is not None else oof
    threshold = youden_threshold(y, calibrated)
    auroc = float(roc_auc_score(y, oof)) if len(np.unique(y)) == 2 else float("nan")
    base = factory().fit(X, y)
    return CalibratedModel(base=base, iso=iso, threshold=threshold, inner_oof_auroc=auroc)
