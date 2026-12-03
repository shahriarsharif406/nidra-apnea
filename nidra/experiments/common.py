"""Shared cross-validation runner: fit per fold, collect out-of-fold (OOF) predictions."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from nidra.eval.ahi import estimate_ami, reference_ami
from nidra.eval.bootstrap import cluster_bootstrap_multi
from nidra.eval.metrics import minute_metrics, reliability_bins, risk_coverage
from nidra.eval.splits import Split
from nidra.features.build import FEATURE_NAMES
from nidra.models.calibration import fit_calibrated
from nidra.models.feature_model import make_model

METRIC_KEYS = ["auroc", "accuracy", "sensitivity", "specificity", "brier", "ece", "coverage"]
POLICIES = ("exclude", "as_negative")
OOF_COLUMNS = ["record_id", "group", "minute", "label", "sqi", "abstain", "p", "threshold", "fold", "repeat",
               "model_id", "protocol"]


def run_cv(df: pd.DataFrame, splits: list[Split], model_id: str, cfg: dict[str, Any], seed: int,
           inner_group_col: str, protocol: str, repeat: int = 0) -> pd.DataFrame:
    """For each fold: rows with label in {0,1} and not abstained in train -> fit_calibrated(make_model(...)).
    Predict ALL test rows (abstained too; abstention is applied at metric time).
    Returns OOF frame: record_id, group, minute, label, sqi, abstain, p, threshold, fold, repeat, model_id,
    protocol. Every test row appears exactly once per repeat (assert).

    ``group`` is the subject group (``record_id`` if the table has no ``group`` column) and is what the
    bootstrap resamples; ``inner_group_col`` only decides how the training part is split for calibration.
    """
    labels = df["label"].to_numpy()
    abstain = df["abstain"].to_numpy(dtype=bool)
    X_all = df[FEATURE_NAMES].to_numpy(dtype=float)
    inner = df[inner_group_col].to_numpy()
    parts = []
    for fold, (train, test) in enumerate(splits):
        fit_rows = train[np.isin(labels[train], (0, 1)) & ~abstain[train]]
        model = fit_calibrated(lambda: make_model(model_id, cfg, seed, FEATURE_NAMES),
                               X_all[fit_rows], labels[fit_rows], inner[fit_rows], cfg, seed)
        part = df.iloc[test][["record_id", "minute", "label", "sqi", "abstain"]].copy()
        part.insert(1, "group", df["group"].iloc[test].to_numpy() if "group" in df else part["record_id"].to_numpy())
        part["p"] = model.predict_proba(X_all[test])
        part["threshold"] = model.threshold
        part["fold"], part["repeat"], part["model_id"], part["protocol"] = fold, repeat, model_id, protocol
        parts.append(part)
    oof = pd.concat(parts, ignore_index=True)[OOF_COLUMNS]
    tested = np.concatenate([te for _, te in splits])
    assert len(tested) == len(np.unique(tested)), "a row was tested more than once in one repeat"
    return oof


def _boot_stats(d: pd.DataFrame) -> dict[str, float]:
    """All headline minute metrics under both abstain policies, as flat 'policy.metric' keys."""
    out: dict[str, float] = {}
    y, p, thr, ab = d["label"].to_numpy(), d["p"].to_numpy(), d["threshold"].to_numpy(), d["abstain"].to_numpy()
    for policy in POLICIES:
        m = minute_metrics(y, p, thr, ab, policy)
        out.update({f"{policy}.{k}": m[k] for k in METRIC_KEYS})
    return out


def per_record_table(oof: pd.DataFrame) -> pd.DataFrame:
    """One row per record (first repeat): minute accuracy on non-abstained labelled minutes, AMI reference and
    estimate (apnea-minutes/hour), coverage."""
    rows = []
    for rid, d in oof.groupby("record_id", sort=True):
        lab = d["label"].to_numpy()
        keep = (lab >= 0) & ~d["abstain"].to_numpy()
        pred = (d["p"].to_numpy() >= d["threshold"].to_numpy())
        est = estimate_ami(d["p"].to_numpy(), d["threshold"].to_numpy(), d["abstain"].to_numpy())
        rows.append({"record_id": rid, "group": d["group"].iloc[0], "n_minutes": len(d),
                     "coverage": est["coverage"],
                     "minute_accuracy": float((pred[keep] == (lab[keep] == 1)).mean()) if keep.any() else np.nan,
                     "ami_ref": reference_ami(lab), "ami_hat": est["ami"]})
    return pd.DataFrame(rows)


def summarise_oof(oof: pd.DataFrame, cluster_col: str, cfg: dict[str, Any], seed: int) -> dict[str, Any]:
    """Minute metrics (both abstain policies) with cluster-bootstrap CIs for: auroc, accuracy, sensitivity,
    specificity, brier, ece, coverage. With several repeats: point = mean over repeats; CI from the bootstrap
    of repeat 0 (stated in the output as "ci_from": "repeat0"). Also per-record table (record_id, minute
    accuracy, ami_ref, ami_hat) for failures and demo.

    Output keys: n_repeats, ci_from, n_minutes_labelled, n_clusters, metrics {policy: {metric: ci dict + per_repeat}},
    threshold {mean, min, max}, reliability (pooled repeat 0, non-abstained), risk_coverage, per_record (list).
    """
    ev = cfg["eval"]
    repeats = sorted(oof["repeat"].unique())
    first = oof[oof["repeat"] == repeats[0]]
    per_repeat = [_boot_stats(oof[oof["repeat"] == r]) for r in repeats]
    boot = cluster_bootstrap_multi(first, cluster_col, _boot_stats, ev["bootstrap_B"], seed, ev["alpha"])
    metrics: dict[str, dict[str, Any]] = {p: {} for p in POLICIES}
    for key, ci in boot.items():
        policy, metric = key.split(".", 1)
        values = [r[key] for r in per_repeat]
        ci = dict(ci)
        ci["point"] = float(np.nanmean(values)) if not np.all(np.isnan(values)) else float("nan")
        ci["per_repeat"] = values
        metrics[policy][metric] = ci
    lab = first["label"].to_numpy()
    keep = (lab >= 0) & ~first["abstain"].to_numpy()
    thr_mean = float(first["threshold"].mean())
    rel = reliability_bins(lab[keep], first["p"].to_numpy()[keep])
    rel["ece"] = metrics["exclude"]["ece"]["point"]
    return {
        "n_repeats": len(repeats), "ci_from": "repeat0", "n_minutes_labelled": int((lab >= 0).sum()),
        "n_clusters": int(first[cluster_col].nunique()), "metrics": metrics,
        "threshold": {"mean": thr_mean, "min": float(first["threshold"].min()), "max": float(first["threshold"].max())},
        "reliability": rel,
        "risk_coverage": risk_coverage(lab, first["p"].to_numpy(), thr_mean, first["sqi"].to_numpy()),
        "per_record": per_record_table(first).to_dict(orient="records"),
    }


def attach_groups(df: pd.DataFrame, groups: dict[str, str]) -> pd.DataFrame:
    """Add the ``group`` column (subject group id) from a record_id -> group_id mapping."""
    out = df.copy()
    out["group"] = out["record_id"].map(groups)
    if out["group"].isna().any():
        raise KeyError(f"records without a subject group: {sorted(out.loc[out['group'].isna(), 'record_id'].unique())}")
    return out
