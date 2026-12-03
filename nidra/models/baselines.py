"""B0 and B1 baselines as sklearn-compatible classifiers (fit / predict_proba / classes_)."""
from __future__ import annotations

import numpy as np
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin

from nidra.eval.metrics import youden_cut


class PriorBaseline(BaseEstimator, ClassifierMixin):
    """B0: predict_proba returns the training apnea prevalence for every row (AUROC = 0.5 by construction)."""

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PriorBaseline":
        self.classes_ = np.array([0, 1])
        self.prevalence_ = float(np.mean(np.asarray(y) == 1))
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p = np.full(len(X), self.prevalence_)
        return np.column_stack([1 - p, p])


class CVHRRule(BaseEstimator, ClassifierMixin):
    """B1: apdet-like single-feature rule on ``feature_index`` (column of cvhr_vlf_log in X).

    fit: threshold = value maximising Youden J on training rows (NaN rows ignored); scale = training IQR.
    predict_proba[:, 1] = sigmoid((x - threshold) / scale); NaN x -> training prevalence.
    One learned number (threshold) — that is the point of a classical baseline.
    """

    def __init__(self, feature_index: int = 0) -> None:
        self.feature_index = feature_index

    def fit(self, X: np.ndarray, y: np.ndarray) -> "CVHRRule":
        x = np.asarray(X, dtype=float)[:, self.feature_index]
        finite = np.isfinite(x)
        self.classes_ = np.array([0, 1])
        self.prevalence_ = float(np.mean(np.asarray(y) == 1))
        yy = np.asarray(y)[finite]
        if len(np.unique(yy)) < 2:  # one class only: no rule can be learned, fall back to the prior
            self.threshold_, self.scale_ = 0.0, 1.0
            return self
        self.threshold_ = youden_cut(yy, x[finite])
        q1, q3 = np.percentile(x[finite], [25, 75])
        self.scale_ = float(q3 - q1) if q3 > q1 else 1.0
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        x = np.asarray(X, dtype=float)[:, self.feature_index]
        p = expit((x - self.threshold_) / self.scale_)
        p = np.where(np.isfinite(x), p, self.prevalence_)
        return np.column_stack([1 - p, p])
