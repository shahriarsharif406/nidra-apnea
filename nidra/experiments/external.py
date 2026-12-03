"""External validation E1: train on all Apnea-ECG, test on UCDDB (EVAL_PROTOCOL §5, §8)."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from nidra.data.registry import iter_recordings
from nidra.eval.ahi import (SEVERITY_NAMES, bland_altman, estimate_ami, fit_ami_to_ahi, reference_ahi,
                            severity_agreement, severity_class)
from nidra.eval.bootstrap import record_bootstrap
from nidra.eval.metrics import weighted_kappa
from nidra.experiments.common import summarise_oof
from nidra.features.build import FEATURE_NAMES, features_cache_key
from nidra.models.calibration import fit_calibrated
from nidra.models.feature_model import make_model
from nidra.provenance import make_envelope, nan_to_none, write_result
from nidra.signal.quality import record_insufficient

log = logging.getLogger(__name__)


def ucddb_references(cfg: dict[str, Any], cache_dir: str | Path) -> dict[str, dict[str, Any]]:
    """Reference AHI per UCDDB record from the scored events and the hypnogram (cached as JSON).

    Used ONLY as ground truth for evaluation; never an input of any feature or model. Each value:
    {"ahi", "n_events", "tst_h", "n_epochs_unknown", "ahi_sleep_only", "n_events_sleep_only"}.
    """
    path = Path(cache_dir) / f"ucddb_refs_{cfg['data']['source']}_{features_cache_key(cfg)}.json"
    if not path.exists():
        refs = {}
        for rec in iter_recordings("ucddb", cfg):
            full = reference_ahi(rec.events, rec.stages)
            sleep = reference_ahi(rec.events, rec.stages, sleep_only_events=True)
            refs[rec.record_id] = {**full, "ahi_sleep_only": sleep["ahi"], "n_events_sleep_only": sleep["n_events"]}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(nan_to_none(refs)))
    return {k: {kk: (np.nan if vv is None else vv) for kk, vv in v.items()}  # JSON null -> NaN
            for k, v in json.loads(path.read_text()).items()}


def train_final_model(df_apnea: pd.DataFrame, cfg: dict[str, Any], results_dir: str | Path, model_id: str = "M2"):
    """fit_calibrated on all labelled, non-abstained Apnea-ECG minutes with inner groups = subject groups.
    Saves results/models/final_<model_id>.joblib with {"model", "feature_names", "threshold",
    "config_hash", "envelope"}. Returns the CalibratedModel."""
    import joblib

    use = df_apnea["label"].isin([0, 1]) & ~df_apnea["abstain"]
    rows = df_apnea[use]
    model = fit_calibrated(lambda: make_model(model_id, cfg, cfg["seed"], FEATURE_NAMES),
                           rows[FEATURE_NAMES].to_numpy(dtype=float), rows["label"].to_numpy(),
                           rows["group"].to_numpy(), cfg, cfg["seed"])
    envelope = make_envelope(cfg, "apnea-ecg", df_apnea["data_source"].iloc[0], protocol="E1")
    out = Path(results_dir) / "models"
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "feature_names": FEATURE_NAMES, "threshold": model.threshold,
                 "config_hash": envelope["config_hash"], "envelope": envelope, "config": cfg,
                 "mapping": {"a": 1.0, "b": 0.0, "source": "identity", "n_pairs": 0}}, out / f"final_{model_id}.joblib")
    return model


def _ami_to_ahi_mapping(apnea_info: pd.DataFrame, results_dir: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    """(a, b) of AHI = a*AMI + b fitted on Apnea-ECG records that document an AHI, using their HELD-OUT (H1
    repeat 0) AMI estimates; identity (1, 0) if the documentation has no AHI, the H1 file is missing or < 5 pairs."""
    identity = {"a": 1.0, "b": 0.0, "source": "identity", "n_pairs": 0}
    oof_path = results_dir / "oof_apnea_ecg_H1.csv.gz"
    if cfg["ahi"]["mapping"] == "identity" or "ahi_doc" not in apnea_info or not oof_path.exists():
        return identity
    oof = pd.read_csv(oof_path)
    oof = oof[oof["repeat"] == 0]
    ami, ahi = [], []
    for rid, d in oof.groupby("record_id"):
        if rid in apnea_info.index and pd.notna(apnea_info.loc[rid, "ahi_doc"]):
            ami.append(estimate_ami(d["p"].to_numpy(), d["threshold"].to_numpy(), d["abstain"].to_numpy())["ami"])
            ahi.append(float(apnea_info.loc[rid, "ahi_doc"]))
    a, b = fit_ami_to_ahi(np.array(ami), np.array(ahi))
    n_pairs = int(np.sum(np.isfinite(ami) & np.isfinite(ahi)))
    return identity if (a, b) == (1.0, 0.0) and n_pairs < 5 else {"a": a, "b": b, "source": "apnea-ecg-doc-ahi",
                                                                   "n_pairs": n_pairs}


def _loo_recalibrated(ami: np.ndarray, ahi_ref: np.ndarray) -> np.ndarray:
    """Secondary estimate: for each record, refit AHI = a*AMI + b on all OTHER scored UCDDB records."""
    out = np.full(len(ami), np.nan)
    for i in range(len(ami)):
        if not np.isfinite(ami[i]):
            continue
        others = np.arange(len(ami)) != i
        a, b = fit_ami_to_ahi(ami[others], ahi_ref[others])
        out[i] = max(a * ami[i] + b, 0.0)
    return out


def _record_ci(est: np.ndarray, ref: np.ndarray, fn, cfg: dict[str, Any]) -> dict[str, Any]:
    ev = cfg["eval"]
    return record_bootstrap({"est": est, "ref": ref}, fn, ev["bootstrap_B"], cfg["seed"], ev["alpha"])


def _mae(est: np.ndarray, ref: np.ndarray) -> float:
    return float(np.mean(np.abs(est - ref)))


def _screen(est: np.ndarray, ref: np.ndarray, which: str, edge: float = 15.0) -> float:
    pos_ref, pos_est = ref >= edge, est >= edge
    if which == "sensitivity":
        return float((pos_est & pos_ref).sum() / pos_ref.sum()) if pos_ref.any() else float("nan")
    return float((~pos_est & ~pos_ref).sum() / (~pos_ref).sum()) if (~pos_ref).any() else float("nan")


def _record_level_stats(ok: pd.DataFrame, ref_col: str, est_col: str, cfg: dict[str, Any]) -> dict[str, Any]:
    """MAE, Bland-Altman, severity agreement and screening at AHI 15 with record-bootstrap CIs."""
    est, ref = ok[est_col].to_numpy(float), ok[ref_col].to_numpy(float)
    ba = bland_altman(est, ref)
    sev = severity_agreement(est, ref)
    ci = lambda fn: _record_ci(est, ref, fn, cfg)  # noqa: E731
    return {
        "mae": ci(_mae),
        "bland_altman": {**ba, "bias": ci(lambda est, ref: float(np.mean(est - ref)))},
        "severity": {"labels": SEVERITY_NAMES, "confusion": sev["confusion"],
                     "kappa_linear": ci(lambda est, ref: weighted_kappa(severity_class(ref), severity_class(est))),
                     "exact_agreement": sev["exact_agreement"], "at5": sev["at5"]},
        "screen15": {k: sev["at15"][k] for k in ("tp", "fn", "fp", "tn")}
                    | {"sensitivity": ci(lambda est, ref: _screen(est, ref, "sensitivity")),
                       "specificity": ci(lambda est, ref: _screen(est, ref, "specificity"))},
    }


def run_external(df_apnea: pd.DataFrame, df_ucddb: pd.DataFrame, ucddb_refs: dict[str, dict[str, Any]],
                 apnea_info: pd.DataFrame, cfg: dict[str, Any], results_dir: str | Path) -> dict[str, Any]:
    """1) train_final_model; 2) predict every UCDDB minute; 3) per record: estimate_ami, status
    (insufficient_signal if record_insufficient), AHI_hat = a*AMI + b with (a, b) from Apnea-ECG AHI if
    available (mapping source "apnea-ecg-doc-ahi") else (1, 0) ("identity"); secondary AHI_hat_recal by
    leave-one-out fit on the other UCDDB records; 4) record-level: MAE (primary) + bland_altman +
    severity_agreement, all with record_bootstrap CIs; minute-level metrics with record-cluster CIs;
    sensitivity analysis with sleep_only_events reference.
    Writes results/external_ucddb.json and results/external_ucddb_per_record.csv and
    results/oof_ucddb_E1.csv.gz. Payload includes "criteria" for the §11 screening bar.

    A record is also "insufficient_signal" when its analysable time is below cfg["ahi"]["min_record_hours"]
    (an AHI from a few minutes of ECG is not reported). ``status_reason`` says which rule fired.
    """
    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = train_final_model(df_apnea, cfg, out_dir)
    mapping = _ami_to_ahi_mapping(apnea_info, out_dir, cfg)
    import joblib

    bundle_path = out_dir / "models" / f"final_{cfg['models']['primary']}.joblib"
    bundle = joblib.load(bundle_path)
    joblib.dump({**bundle, "mapping": mapping}, bundle_path)  # nidra.predict reports AHI with this mapping
    edges, q = cfg["ahi"], cfg["quality"]

    df = df_ucddb.copy()
    df["p"] = model.predict_proba(df[FEATURE_NAMES].to_numpy(dtype=float))
    df["threshold"] = model.threshold
    df["group"] = df["record_id"]
    df["fold"], df["repeat"], df["model_id"], df["protocol"] = 0, 0, cfg["models"]["primary"], "E1"

    rows = []
    for rid, d in df.groupby("record_id", sort=True):
        est = estimate_ami(d["p"].to_numpy(), model.threshold, d["abstain"].to_numpy())
        too_few = record_insufficient(d["abstain"].to_numpy(), q["record_max_abstain_fraction"])
        too_short = est["analysable_h"] < edges["min_record_hours"]
        insufficient = too_few or too_short or not np.isfinite(est["ami"])
        ref = ucddb_refs[rid]
        ahi_hat = max(mapping["a"] * est["ami"] + mapping["b"], 0.0) if not insufficient else np.nan
        rows.append({
            "dataset": "ucddb", "record_id": rid, "protocol": "E1", "ahi_ref": ref["ahi"],
            "ahi_ref_sleep_only": ref["ahi_sleep_only"], "tst_h": ref["tst_h"], "n_events_ref": ref["n_events"],
            "ami_ref": float((d["label"] == 1).sum() / ((d["label"] >= 0).sum() / 60.0)),
            "ami_hat": est["ami"] if not insufficient else np.nan, "ahi_hat": ahi_hat, "coverage": est["coverage"],
            "analysable_h": est["analysable_h"], "status": "insufficient_signal" if insufficient else "ok",
            "status_reason": "abstain_fraction" if too_few else ("too_short" if too_short else ""),
        })
    per = pd.DataFrame(rows)
    ok_mask = (per["status"] == "ok") & per["ahi_ref"].notna()
    per["ahi_hat_recal"] = np.nan
    per.loc[ok_mask, "ahi_hat_recal"] = _loo_recalibrated(per.loc[ok_mask, "ami_hat"].to_numpy(float),
                                                          per.loc[ok_mask, "ahi_ref"].to_numpy(float))
    per["severity_ref"] = [SEVERITY_NAMES[c] if c >= 0 else None for c in severity_class(per["ahi_ref"].to_numpy(float))]
    per["severity_hat"] = [SEVERITY_NAMES[c] if c >= 0 else None for c in severity_class(per["ahi_hat"].to_numpy(float))]

    oof = df[["record_id", "group", "minute", "label", "sqi", "abstain", "p", "threshold", "fold", "repeat",
              "model_id", "protocol"]]
    minute = summarise_oof(oof, "record_id", cfg, cfg["seed"])
    acc = {r["record_id"]: r["minute_accuracy"] for r in minute["per_record"]}
    per["minute_accuracy"] = per["record_id"].map(acc)

    ok = per[ok_mask]
    primary = _record_level_stats(ok, "ahi_ref", "ahi_hat", cfg) if len(ok) >= 3 else {}
    recal = per[ok_mask & per["ahi_hat_recal"].notna()]
    sleep_only = {}
    if len(ok) >= 3:
        so = _record_level_stats(ok, "ahi_ref_sleep_only", "ahi_hat", cfg)
        sleep_only = {"mae": so["mae"], "screen15": so["screen15"]}
    crit = cfg["criteria"]
    sens, spec = (primary["screen15"]["sensitivity"]["point"], primary["screen15"]["specificity"]["point"]) if primary \
        else (float("nan"), float("nan"))
    met = None if not (np.isfinite(sens) and np.isfinite(spec)) else \
        (sens >= crit["screen15_sensitivity_min"] and spec >= crit["screen15_specificity_min"])
    payload = {
        "mapping": mapping, "n_records": int(len(per)), "n_scored": int(len(ok)),
        "n_insufficient": int((per["status"] == "insufficient_signal").sum()),
        "threshold": model.threshold, "per_record": per.to_dict(orient="records"),
        **primary, "mae_recal": _record_ci(recal["ahi_hat_recal"].to_numpy(float), recal["ahi_ref"].to_numpy(float),
                                           _mae, cfg) if len(recal) >= 3 else {},
        "minute_metrics": minute, "sensitivity_sleep_only": sleep_only,
        "criteria": {"C2": {"text": f"E1 sensitivity for AHI >= 15 point estimate >= {crit['screen15_sensitivity_min']} "
                                    f"with specificity >= {crit['screen15_specificity_min']}",
                            "value": sens, "specificity": spec,
                            "status": "NOT EVALUATED" if met is None else ("MET" if met else "NOT MET")}},
    }
    envelope = make_envelope(cfg, "ucddb", df["data_source"].iloc[0], protocol="E1")
    write_result(out_dir / "external_ucddb.json", nan_to_none(payload), envelope)
    per.to_csv(out_dir / "external_ucddb_per_record.csv", index=False)
    oof.to_csv(out_dir / "oof_ucddb_E1.csv.gz", index=False)
    return payload
