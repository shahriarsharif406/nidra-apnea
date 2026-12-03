"""Turn a Recording into a per-minute feature table (one row per minute). Cached to disk."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from nidra.data.types import Recording
from nidra.features.cvhr import CVHR_FEATURES
from nidra.features.edr import EDR_FEATURES
from nidra.features.hrv import HRV_FEATURES, window_hrv_features
from nidra.features.cvhr import window_cvhr_features
from nidra.features.edr import window_edr_features
from nidra.signal.preprocess import preprocess
from nidra.signal.quality import abstain_mask, beat_ok, minute_sqi
from nidra.signal.rpeaks import beat_template, clean_rr, detect_rpeaks, r_amplitudes, resolve_method, rr_series

log = logging.getLogger(__name__)

FEATURE_NAMES: list[str] = HRV_FEATURES + CVHR_FEATURES + EDR_FEATURES
# Non-feature columns every table has (fixed order):
ID_COLUMNS = ["dataset", "data_source", "record_id", "minute", "label", "sqi", "abstain",
              "hr_bpm", "edr_amp", "stage"]
# hr_bpm / edr_amp are raw 60-s values for the demo timeline (NOT normalised, NOT model inputs).
# stage: majority normalised stage in the minute (UCDDB) or -1.


def build_feature_table(rec: Recording, cfg: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Pipeline for one recording:
    preprocess -> detect_rpeaks -> rr_series/clean_rr -> r_amplitudes (/ record median) -> beat_template ->
    beat_ok -> minute_sqi -> for each minute m, window [m*60 - C*60, (m+1)*60 + C*60) with C =
    cfg["features"]["context_min"], clipped to the record -> HRV + CVHR + EDR features.

    Returns (df with ID_COLUMNS + FEATURE_NAMES, record_meta dict {"rpeak_method", "flipped", "native_fs",
    "n_beats", "template": list[float], "info": demographics from the loader} ). label = rec.minute_labels (or -1). abstain from abstain_mask.
    Must not look at labels when computing any feature.
    """
    sig, qual, feat = cfg["signal"], cfg["quality"], cfg["features"]
    pre = preprocess(rec, sig["target_fs"], tuple(sig["band_hz"]))
    fs, ecg = pre.fs, pre.ecg
    n_min = len(ecg) // int(round(60 * fs))
    method = resolve_method(sig["rpeak_method"])
    peaks = detect_rpeaks(ecg, fs, method)
    t_rr, rr = rr_series(peaks, fs)
    lo, hi = sig["rr_valid_range_s"]
    valid = clean_rr(t_rr, rr, lo, hi, sig["rr_max_rel_change"])
    t_beats = peaks / fs
    amp = r_amplitudes(ecg, peaks, fs)
    ref_amp = float(np.median(amp)) if len(amp) else 1.0
    amp_norm = amp / ref_amp if ref_amp > 0 else amp          # gain-free EDR (dimensionless)
    template = beat_template(ecg, peaks, fs)
    ok = beat_ok(ecg, peaks, fs, template, np.concatenate([[False], valid]), qual["template_min_corr"])
    sqi = minute_sqi(peaks, ok, fs, n_min, qual["min_beats_per_minute"])
    abstain = abstain_mask(sqi, qual["abstain_sqi_below"])

    ctx = 60.0 * feat["context_min"]
    rows = []
    for m in range(n_min):
        t0, t1 = max(m * 60.0 - ctx, 0.0), min((m + 1) * 60.0 + ctx, n_min * 60.0)
        row = {}
        row.update(window_hrv_features(t_rr, rr, valid, t0, t1))
        row.update(window_cvhr_features(t_rr, rr, valid, t0, t1))
        row.update(window_edr_features(t_beats, amp_norm, ok, t_rr, rr, t0, t1))
        rows.append(row)
    feats = pd.DataFrame(rows, columns=FEATURE_NAMES)

    in_min = (t_beats // 60).astype(int)
    hr_med = np.full(n_min, np.nan)
    edr_mean = np.full(n_min, np.nan)
    rr_min = (t_rr // 60).astype(int)
    for m in range(n_min):
        hr_sel = valid & (rr_min == m)
        if hr_sel.any():
            hr_med[m] = np.median(60.0 / rr[hr_sel])
        amp_sel = ok & (in_min == m)
        if amp_sel.any():
            edr_mean[m] = amp_norm[amp_sel].mean()
    ids = pd.DataFrame({
        "dataset": rec.dataset, "data_source": rec.data_source, "record_id": rec.record_id,
        "minute": np.arange(n_min), "label": _passthrough_labels(rec, n_min),
        "sqi": sqi, "abstain": abstain, "hr_bpm": hr_med, "edr_amp": edr_mean,
        "stage": _majority_stage(rec, n_min)})
    meta = {"rpeak_method": method, "flipped": bool(pre.flipped), "native_fs": float(pre.native_fs),
            "n_beats": int(len(peaks)), "template": [float(v) for v in template],
            "info": {k: rec.meta[k] for k in ("age", "sex", "height_cm", "weight_kg", "ahi_doc", "ai_doc", "hi_doc",
                                              "split") if k in rec.meta}}
    return pd.concat([ids, feats], axis=1)[ID_COLUMNS + FEATURE_NAMES], meta


def info_from_meta(metas: dict[str, dict]) -> pd.DataFrame:
    """Demographics table (index record_id) rebuilt from the per-record meta stored next to the feature cache,
    so subject grouping gives the same answer whether features were just computed or read from the cache."""
    rows = {rid: m.get("info", {}) for rid, m in metas.items() if m.get("info")}
    df = pd.DataFrame.from_dict(rows, orient="index")
    df.index.name = "record_id"
    return df


def normalize_per_record(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """Within each record_id: (x - median) / (IQR + 1e-9) using only that record's NON-abstained minutes
    (label-free). Adds no columns; returns a copy. Disclosed as transductive-but-label-free (EVAL_PROTOCOL §5)."""
    out = df.copy()
    for rid, idx in df.groupby("record_id").groups.items():
        sub = df.loc[idx]
        ref = sub[~sub["abstain"].astype(bool)]
        if ref.empty:
            ref = sub
        med = ref[feature_cols].median()
        iqr = ref[feature_cols].quantile(0.75) - ref[feature_cols].quantile(0.25)
        out.loc[idx, feature_cols] = (sub[feature_cols] - med) / (iqr + 1e-9)
    return out


def build_dataset_table(dataset: str, cfg: dict[str, Any], cache_dir: str | Path) -> tuple[pd.DataFrame, dict[str, dict]]:
    """Feature table for all records of ``dataset`` (via nidra.data.registry.iter_recordings).
    Cache: ``<cache_dir>/features_<dataset>_<data_source>_<features-config-hash[:12]>.csv.gz`` plus
    ``..._meta.json``; reused if present. Parallel over records with joblib (n_jobs=cfg["n_jobs"]).
    Returns (concatenated normalised table, {record_id: record_meta})."""
    from joblib import Parallel, delayed

    from nidra.data.registry import DATASET_KEYS, DataNotAvailableError, is_verified, iter_recordings

    source = cfg["data"]["source"]
    if source == "physionet" and not is_verified(cfg["data"][f"{DATASET_KEYS[dataset]}_root"]):
        raise DataNotAvailableError(f"run: python scripts/download_data.py --dataset {dataset}")
    key = features_cache_key(cfg)
    base = Path(cache_dir) / f"features_{dataset}_{source}_{key}"
    table_path, meta_path = Path(str(base) + ".csv.gz"), Path(str(base) + "_meta.json")
    if table_path.exists() and meta_path.exists():
        log.info("feature cache hit: %s", table_path)
        df = pd.read_csv(table_path)
        return _restore_dtypes(df), json.loads(meta_path.read_text())

    jobs = Parallel(n_jobs=cfg["n_jobs"])(
        delayed(build_feature_table)(rec, cfg) for rec in iter_recordings(dataset, cfg))
    df = pd.concat([j[0] for j in jobs], ignore_index=True)
    metas = {j[0]["record_id"].iloc[0]: j[1] for j in jobs}
    if cfg["features"]["per_record_normalization"]:
        df = normalize_per_record(df, FEATURE_NAMES)
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    df.to_csv(table_path, index=False)
    meta_path.write_text(json.dumps(metas))
    return _restore_dtypes(pd.read_csv(table_path)), metas


def features_cache_key(cfg: dict[str, Any]) -> str:
    """12-hex key of everything that changes feature values (also keys other per-dataset caches)."""
    from nidra.config import config_hash

    return config_hash(_features_config(cfg))[:12]


def _features_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """The config subset that changes feature values; used to key the cache."""
    sub = {k: cfg[k] for k in ("signal", "quality", "features")}
    sub["data"] = {"source": cfg["data"]["source"], "limit_records": cfg["data"].get("limit_records")}
    if cfg["data"]["source"] == "synthetic":
        sub["synthetic"], sub["seed"] = cfg["synthetic"], cfg["seed"]
    return sub


def _restore_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """CSV round-trip loses dtypes; restore the fixed ones."""
    df["abstain"] = df["abstain"].astype(bool)
    df["label"] = df["label"].astype(np.int8)
    df["stage"] = df["stage"].astype(np.int8)
    df["minute"] = df["minute"].astype(int)
    df["sqi"] = df["sqi"].astype(np.float32)
    return df


def _passthrough_labels(rec: Recording, n_min: int) -> np.ndarray:
    """Copy reference labels into the table as a plain column (never an input of any feature)."""
    out = np.full(n_min, -1, dtype=np.int8)
    if rec.minute_labels is not None:
        k = min(n_min, len(rec.minute_labels))
        out[:k] = rec.minute_labels[:k]
    return out


def _majority_stage(rec: Recording, n_min: int) -> np.ndarray:
    """Most frequent normalised stage among the two 30-s epochs of each minute (-1 if unknown/absent)."""
    out = np.full(n_min, -1, dtype=np.int8)
    if rec.stages is None:
        return out
    for m in range(min(n_min, len(rec.stages) // 2)):
        pair = rec.stages[2 * m:2 * m + 2]
        known = pair[pair >= 0]
        out[m] = np.bincount(known).argmax() if len(known) else -1
    return out
