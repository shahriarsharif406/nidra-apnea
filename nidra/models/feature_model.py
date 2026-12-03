"""Model factory. All hyper-parameters come from cfg["models"]; nothing is tuned on test data."""
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import ClassifierMixin

from nidra.models.baselines import CVHRRule, PriorBaseline

MODEL_IDS = ["B0", "B1", "M1", "M2"]
CLIP = 10.0  # per-record robust z-scores are clipped to +-10 for the logistic model (outlier guard)


def _clip_robust_z(X: np.ndarray) -> np.ndarray:
    """Winsorise the per-record normalised features. Tree models do not care; a logistic model does, because a
    near-zero IQR in one night can turn an ordinary value into a huge z-score. Logged as a deviation."""
    return np.clip(X, -CLIP, CLIP)


def make_model(model_id: str, cfg: dict[str, Any], seed: int, feature_names: list[str]) -> ClassifierMixin:
    """Return an unfitted estimator.
    B0 -> PriorBaseline(); B1 -> CVHRRule(feature_index=feature_names.index("cvhr_vlf_log"));
    M1 -> Pipeline(SimpleImputer(median), StandardScaler(), LogisticRegression(C, max_iter=2000,
          class_weight=None, random_state=seed));
    M2 -> lightgbm.LGBMClassifier(**cfg["models"]["M2"], random_state=seed, n_jobs=cfg["n_jobs"],
          verbose=-1) (LightGBM handles NaN natively — no imputer).
    M3 -> raise NotImplementedError("optional CNN, see nidra/models/cnn.py").
    """
    if model_id == "B0":
        return PriorBaseline()
    if model_id == "B1":
        return CVHRRule(feature_index=feature_names.index("cvhr_vlf_log"))
    if model_id == "M1":
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import FunctionTransformer, StandardScaler

        return Pipeline([
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("clip", FunctionTransformer(_clip_robust_z)),
            ("scale", StandardScaler()),
            ("logreg", LogisticRegression(C=cfg["models"]["M1"]["C"], max_iter=2000, class_weight=None,
                                          random_state=seed)),
        ])
    if model_id == "M2":
        import lightgbm

        return lightgbm.LGBMClassifier(**cfg["models"]["M2"], random_state=seed, n_jobs=cfg["n_jobs"], verbose=-1)
    if model_id == "M3":
        raise NotImplementedError("optional CNN, see nidra/models/cnn.py")
    raise ValueError(f"unknown model id {model_id!r}; expected one of {MODEL_IDS}")
