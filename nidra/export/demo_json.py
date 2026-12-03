"""Write demo/data/*.json exactly as specified in docs/DATA_CONTRACT.md and validate each file against
docs/schemas/*.schema.json (jsonschema). Refuses synthetic results unless allow_synthetic=True (UI dev only),
in which case manifest.synthetic_watermark = true.

Only held-out nights are exported: Apnea-ECG nights come from the H1 out-of-fold predictions (repeat 0, so the
model that scored a night never saw that person), UCDDB nights from the external E1 run.
"""
from __future__ import annotations

import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from jsonschema import Draft202012Validator
from referencing import Registry, Resource

from nidra.eval.ahi import SEVERITY_NAMES
from nidra.eval.metrics import minute_metrics
from nidra.provenance import SyntheticDataError, assert_headline_allowed, nan_to_none, protocol_commit, read_result

log = logging.getLogger(__name__)
SCHEMA_DIR = Path(__file__).resolve().parents[2] / "docs" / "schemas"
CI_KEYS = ("point", "lo", "hi", "B", "n_clusters", "method")
NIGHT_BUDGET_BYTES = 60_000
WHY = {
    "L1": "Random minutes: minutes of the same night (and overlapping neighbours) are in both training and test.",
    "L2": "Official split: some test nights belong to people who also appear in the training nights.",
    "H1": "Whole people are held out: the model never sees the tested person in training.",
    "H1_record": "Held-out unit is one night: a person's second night can still sit in the training data.",
}
PROTOCOL_LABEL = {"L1": "L1 random minutes", "L2": "L2 official split", "H1": "H1 subject-grouped",
                  "H1_record": "H1 record-level groups"}
LEAKS = {"L1": True, "L2": True, "H1": False, "H1_record": True}


@lru_cache(maxsize=1)
def _registry() -> Registry:
    reg = Registry()
    for f in SCHEMA_DIR.glob("*.json"):
        doc = json.loads(f.read_text(encoding="utf-8"))
        reg = reg.with_resource(doc["$id"], Resource.from_contents(doc))
    return reg


def validator(schema_name: str) -> Draft202012Validator:
    """Validator for docs/schemas/<schema_name>.schema.json with $refs to the sibling schemas resolved."""
    schema = json.loads((SCHEMA_DIR / f"{schema_name}.schema.json").read_text(encoding="utf-8"))
    return Draft202012Validator(schema, registry=_registry())


def _ci(d: dict[str, Any] | None) -> dict[str, Any]:
    """Keep only the schema's CI fields (drops bootstrap bookkeeping such as n_nan, per_repeat)."""
    return {k: d[k] for k in CI_KEYS if d and k in d}


def _write(path: Path, doc: dict[str, Any], schema_name: str) -> Path:
    """Compact UTF-8 JSON, NaN -> null, validated against its schema before it is written."""
    doc = nan_to_none(doc)
    validator(schema_name).validate(doc)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    return path


def select_demo_nights(per_record_apnea: Any, failures: list[dict[str, Any]], n: int) -> list[str]:
    """Deterministic pick of Apnea-ECG held-out (H1) nights: highest AMI_ref, lowest AMI_ref, median AMI_ref,
    worst F4 failure (if any), x07 (subject-overlap example, if present), then fill by AMI_ref quantiles up to
    n. All UCDDB nights are exported separately (not counted in n)."""
    df = pd.DataFrame(per_record_apnea).dropna(subset=["ami_ref"]).sort_values(["ami_ref", "record_id"]).reset_index(drop=True)
    ids = df["record_id"].tolist()
    picks: list[str] = []

    def add(rid: str | None) -> None:
        if rid is not None and rid in ids and rid not in picks:
            picks.append(rid)

    if ids:
        add(ids[-1]), add(ids[0]), add(ids[len(ids) // 2])
        f4 = df[df["record_id"].isin([c["record_id"] for c in failures if "F4" in c["codes"]])]
        add(f4.sort_values(["minute_accuracy", "record_id"])["record_id"].iloc[0] if len(f4) else None)
        add("x07")
        for pos in np.linspace(0, len(ids) - 1, n + 2)[1:-1].round().astype(int):
            add(ids[pos])
        for rid in ids:
            add(rid)
    return picks[:n]


def extract_ecg_snippets(record_id: str, dataset: str, oof_record: Any, cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Up to 2 snippets of 30 s preprocessed ECG at 100 Hz (mV, 3 dp) with R-peak indices: one from the
    highest-probability correctly-flagged apnea minute, one from a confidently normal minute."""
    from nidra.data.registry import load_recording
    from nidra.signal.preprocess import preprocess
    from nidra.signal.rpeaks import detect_rpeaks

    d = oof_record.reset_index(drop=True)
    usable = ~d["abstain"].to_numpy(dtype=bool)
    hit = usable & (d["label"] == 1).to_numpy() & (d["p"] >= d["threshold"]).to_numpy()
    calm = usable & (d["label"] == 0).to_numpy()
    wanted = []
    if hit.any():
        wanted.append(("apnea", int(d.loc[np.flatnonzero(hit)[np.argmax(d["p"].to_numpy()[hit])], "minute"])))
    if calm.any():
        wanted.append(("normal", int(d.loc[np.flatnonzero(calm)[np.argmin(d["p"].to_numpy()[calm])], "minute"])))
    if not wanted:
        return []
    sig = cfg["signal"]
    pre = preprocess(load_recording(dataset, record_id, cfg), sig["target_fs"], tuple(sig["band_hz"]))
    peaks = detect_rpeaks(pre.ecg, pre.fs, sig["rpeak_method"])
    seconds = int(cfg["demo"]["snippet_seconds"])
    out = []
    for kind, minute in wanted:
        start_s = minute * 60 + (60 - seconds) / 2
        a, b = int(start_s * pre.fs), int((start_s + seconds) * pre.fs)
        if b > len(pre.ecg):
            continue
        out.append({"kind": kind, "start_s": float(start_s), "fs": 100,
                    "mv": [round(float(v), 3) for v in pre.ecg[a:b]],
                    "rpeaks": [int(p - a) for p in peaks[(peaks >= a) & (peaks < b)]]})
    return out


def export_night(oof_record: Any, rec_meta: dict[str, Any], ecg_snippets: list[dict[str, Any]],
                 summary: dict[str, Any], envelope: dict[str, Any], out_dir: str | Path) -> Path:
    """Write demo/data/nights/<record_id>.json (schema night.schema.json). Probabilities rounded to 3 dp,
    hr to 1 dp, edr to 3 dp; NaN -> null.

    ``rec_meta`` carries: record_id, dataset, protocol, held_out_note, failure_codes, and the per-minute
    ``hr_bpm`` / ``edr`` / ``stage`` (None for Apnea-ECG) arrays taken from the feature table.
    """
    d = oof_record.sort_values("minute")
    n = len(d)

    def col(values: Any, nd: int) -> list[float | None]:
        arr = np.asarray(values, dtype=float)
        return [None if not np.isfinite(v) else round(float(v), nd) for v in arr]

    minutes = {
        "t_min": [int(v) for v in d["minute"]], "prob": col(d["p"], 3),
        "label": [int(v) for v in d["label"]], "abstain": [int(bool(v)) for v in d["abstain"]],
        "sqi": col(d["sqi"], 3), "hr_bpm": col(rec_meta["hr_bpm"], 1), "edr": col(rec_meta["edr"], 3),
        "stage": None if rec_meta.get("stage") is None else [int(v) for v in rec_meta["stage"]],
    }
    lengths = {k: len(v) for k, v in minutes.items() if v is not None}
    if len(set(lengths.values())) != 1 or n not in lengths.values():
        raise ValueError(f"{rec_meta['record_id']}: minutes arrays differ in length: {lengths}")
    env = {**envelope, "protocol": rec_meta["protocol"]}
    doc = {"envelope": env, "record_id": rec_meta["record_id"], "dataset": rec_meta["dataset"],
           "protocol": rec_meta["protocol"], "held_out_note": rec_meta["held_out_note"], "minute_s": 60,
           "threshold": round(float(d["threshold"].iloc[0]), 3), "minutes": minutes, "summary": summary,
           "ecg_snippets": ecg_snippets, "failure_codes": rec_meta.get("failure_codes", [])}
    path = _write(Path(out_dir) / "nights" / f"{rec_meta['record_id']}.json", doc, "night")
    if path.stat().st_size > NIGHT_BUDGET_BYTES:
        log.warning("%s is %d bytes (> %d budget)", path.name, path.stat().st_size, NIGHT_BUDGET_BYTES)
    return path


def _night_summary(d: pd.DataFrame, extra: dict[str, Any]) -> dict[str, Any]:
    """Per-night summary block: coverage, AMI, minute accuracy/sensitivity/specificity at the night's threshold."""
    lab, ab = d["label"].to_numpy(), d["abstain"].to_numpy(dtype=bool)
    m = minute_metrics(lab, d["p"].to_numpy(), d["threshold"].to_numpy(), ab, "exclude")
    return {"n_minutes": int(len(d)), "coverage": float(1 - ab.mean()), "minute_accuracy": m["accuracy"],
            "minute_sensitivity": m["sensitivity"], "minute_specificity": m["specificity"], **extra}


def _leakage_doc(env: dict[str, Any], leak: dict[str, Any]) -> dict[str, Any]:
    protocols = [{"id": pid, "name": PROTOCOL_LABEL[pid], "leaks": LEAKS[pid], "why": WHY[pid],
                  "metrics": {k: _ci(v) for k, v in leak["protocols"][pid]["metrics"]["exclude"].items()
                              if k in ("auroc", "accuracy", "sensitivity", "specificity")}}
                 for pid in ("L1", "L2", "H1", "H1_record") if pid in leak["protocols"]]
    gaps = [{"from": gid.split("-")[0], "to": gid.split("-")[1], "metric": metric, "ci": _ci(ci)}
            for gid, per_metric in leak["gaps"].items() for metric, ci in per_metric.items()]
    return {"envelope": env, "n_records": leak["n_records"], "n_minutes": leak["n_minutes"],
            "n_subject_groups": leak["n_subject_groups"], "protocols": protocols, "gaps": gaps}


def _ahi_doc(env: dict[str, Any], ext: dict[str, Any]) -> dict[str, Any]:
    if "mae" not in ext:
        raise ValueError("cannot export the demo: too few scored UCDDB records for record-level statistics")
    recs = [{k: r[k] for k in ("record_id", "ahi_ref", "ahi_hat", "ahi_hat_recal", "severity_ref", "severity_hat",
                               "tst_h", "coverage", "status")} for r in ext["per_record"]]
    ba, sev, s15 = ext["bland_altman"], ext["severity"], ext["screen15"]
    doc = {"envelope": env, "mapping": {k: ext["mapping"][k] for k in ("a", "b", "source")}, "records": recs,
           "mae": _ci(ext["mae"]),
           "bland_altman": {"bias": _ci(ba["bias"]), "loa_lo": ba["loa_lo"], "loa_hi": ba["loa_hi"],
                            "prop_bias_slope": ba["prop_bias_slope"], "n": ba["n"]},
           "severity": {"labels": sev["labels"], "confusion": sev["confusion"], "kappa_linear": _ci(sev["kappa_linear"])},
           "screen15": {**{k: s15[k] for k in ("tp", "fn", "fp", "tn")}, "sensitivity": _ci(s15["sensitivity"]),
                        "specificity": _ci(s15["specificity"])},
           "minute_metrics": {k: _ci(v) for k, v in ext["minute_metrics"]["metrics"]["exclude"].items()}}
    if ext.get("mae_recal"):
        doc["mae_recal"] = _ci(ext["mae_recal"])
    return doc


def _check_out_dir(out_dir: Path, synthetic: bool) -> None:
    if synthetic and out_dir.name == "data" and out_dir.parent.name == "demo":
        raise ValueError("synthetic output must go to demo/data_synthetic, never demo/data")


def export_demo(results_dir: str | Path, out_dir: str | Path, cfg: dict[str, Any],
                allow_synthetic: bool = False) -> list[Path]:
    """Write manifest.json, leakage.json, ahi_ucddb.json, calibration.json, failures.json, nights/*.json;
    validate every file; return written paths. Raises SyntheticDataError if results are synthetic and
    allow_synthetic is False."""
    from nidra.features.build import build_dataset_table

    res, out = Path(results_dir), Path(out_dir)
    env_l, leak = read_result(res / "leakage.json")
    env_h, models = read_result(res / "h1_models.json")
    env_e, ext = read_result(res / "external_ucddb.json")
    env_f, fail = read_result(res / "failures.json")
    synthetic = False
    for env in (env_l, env_h, env_e, env_f):
        try:
            assert_headline_allowed(env)
        except SyntheticDataError:
            if not allow_synthetic:
                raise
            synthetic = True
    _check_out_dir(out, synthetic)

    paths = [_write(out / "leakage.json", _leakage_doc(env_l, leak), "leakage"),
             _write(out / "ahi_ucddb.json", _ahi_doc(env_e, ext), "ahi_ucddb")]
    h1 = leak["protocols"]["H1"]
    cal = {"envelope": env_l, "abstain_threshold": cfg["quality"]["abstain_sqi_below"],
           "reliability": {"H1": h1["reliability"], "E1": ext["minute_metrics"]["reliability"]},
           "risk_coverage": {"H1": h1["risk_coverage"], "E1": ext["minute_metrics"]["risk_coverage"]}}
    paths.append(_write(out / "calibration.json", cal, "calibration"))

    # ---- nights
    cache = Path(cfg["data"]["cache_dir"])
    tables = {ds: build_dataset_table(ds, cfg, cache)[0] for ds in ("apnea-ecg", "ucddb")}
    oof_h1 = pd.read_csv(res / "oof_apnea_ecg_H1.csv.gz")
    oof_h1 = oof_h1[oof_h1["repeat"] == 0]
    oof_e1 = pd.read_csv(res / "oof_ucddb_E1.csv.gz")
    per_h1 = pd.DataFrame(h1["per_record"])
    case_codes = {(c["record_id"], c["protocol"]): c["codes"] for c in fail["cases"]}
    chosen = select_demo_nights(per_h1, fail["cases"], cfg["demo"]["n_nights_apnea_ecg"])
    chosen += [c["record_id"] for c in fail["cases"]  # every listed apnea-ecg failure links to an exported night
               if c["dataset"] == "apnea-ecg" and c["record_id"] not in chosen]
    night_files: dict[tuple[str, str], str] = {}
    manifest_nights: list[dict[str, Any]] = []
    ext_rows = {r["record_id"]: r for r in ext["per_record"]}
    members = oof_h1.groupby("group")["record_id"].unique().apply(lambda v: sorted(v)).to_dict()

    for ds, proto, oof, ids in (("apnea-ecg", "H1", oof_h1, chosen), ("ucddb", "E1", oof_e1, sorted(ext_rows))):
        for rid in ids:
            d = oof[oof["record_id"] == rid].sort_values("minute")
            tab = tables[ds][tables[ds]["record_id"] == rid].sort_values("minute")
            tab = tab.set_index("minute").reindex(d["minute"].to_numpy())
            codes = case_codes.get((rid, proto), [])
            if ds == "apnea-ecg":
                row = per_h1[per_h1["record_id"] == rid].iloc[0]
                grp = d["group"].iloc[0]
                note = (f"H1 repeat 0 fold {int(d['fold'].iloc[0])}: subject group {grp} "
                        f"({','.join(members[grp])}) not in training")
                extra = {"status": "insufficient_signal" if row["coverage"] < 1 - cfg["quality"]["record_max_abstain_fraction"]
                         else "ok", "ami_ref": row["ami_ref"], "ami_hat": row["ami_hat"], "ahi_ref": None, "ahi_hat": None,
                         "severity_ref": None, "severity_hat": None}
                stage = None
            else:
                row = ext_rows[rid]
                note = "E1: model trained only on Apnea-ECG"
                extra = {"status": row["status"], "ami_ref": row["ami_ref"], "ami_hat": row["ami_hat"],
                         "ahi_ref": row["ahi_ref"], "ahi_hat": row["ahi_hat"], "severity_ref": row["severity_ref"],
                         "severity_hat": row["severity_hat"]}
                stage = tab["stage"].to_numpy()
            snippets = extract_ecg_snippets(rid, ds, d, cfg)
            meta = {"record_id": rid, "dataset": ds, "protocol": proto, "held_out_note": note,
                    "hr_bpm": tab["hr_bpm"].to_numpy(), "edr": tab["edr_amp"].to_numpy(), "stage": stage,
                    "failure_codes": codes}
            p = export_night(d, meta, snippets, _night_summary(d, extra), env_l, out)
            paths.append(p)
            night_files[(rid, proto)] = f"nights/{rid}.json"
            manifest_nights.append({"record_id": rid, "dataset": ds, "protocol": proto, "file": f"nights/{rid}.json",
                                    "severity_ref": extra["severity_ref"], "has_failure": bool(codes)})

    cases = [{**{k: c[k] for k in ("record_id", "dataset", "protocol", "codes", "direction", "ahi_ref", "ahi_hat",
                                   "explanation")},
              "night_file": night_files.get((c["record_id"], c["protocol"]))} for c in fail["cases"]]
    paths.append(_write(out / "failures.json", {"envelope": env_f, "codes": fail["codes"], "cases": cases}, "failures"))
    paths.append(_write(out / "manifest.json", _manifest(env_l, leak, ext, models, manifest_nights, synthetic), "manifest"))
    return paths


def _manifest(env: dict[str, Any], leak: dict[str, Any], ext: dict[str, Any], models: dict[str, Any],
              nights: list[dict[str, Any]], synthetic: bool) -> dict[str, Any]:
    prot = leak["protocols"]
    gap = leak["gaps"].get("L1-H1", {}).get("auroc")
    criteria = {**models.get("criteria", {}), **ext.get("criteria", {})}
    return {
        "envelope": env, "synthetic_watermark": synthetic, "protocol_commit": "013e953 (first frozen; deviations D-1..D-10 appended later in EVAL_PROTOCOL.md)",
        "headline": {
            "auroc_L1": _ci(prot["L1"]["metrics"]["exclude"]["auroc"]),
            "auroc_L2": _ci(prot["L2"]["metrics"]["exclude"]["auroc"]) if "L2" in prot else None,
            "auroc_H1": _ci(prot["H1"]["metrics"]["exclude"]["auroc"]),
            "auroc_gap_L1_H1": _ci(gap) if gap else {"point": None, "lo": None, "hi": None},
            "ucddb_ahi_mae": _ci(ext["mae"]), "ucddb_sens15": _ci(ext["screen15"]["sensitivity"]),
            "ucddb_spec15": _ci(ext["screen15"]["specificity"]),
            "n_ucddb_scored": ext["n_scored"], "n_ucddb_insufficient": ext["n_insufficient"]},
        "criteria": [{"id": cid, "text": c["text"], "status": c["status"], "value": c.get("value")}
                     for cid, c in sorted(criteria.items())],
        "nights": nights,
        "files": {"leakage": "leakage.json", "ahi_ucddb": "ahi_ucddb.json", "calibration": "calibration.json",
                  "failures": "failures.json"},
        "attribution": [
            "PhysioNet Apnea-ECG Database: Penzel T, Moody GB, Mark RG, Goldberger AL, Peter JH. Computers in "
            "Cardiology 2000;27:255-258. ODC-By 1.0",
            "PhysioNet St. Vincent's University Hospital / University College Dublin Sleep Apnea Database (UCDDB); "
            "ODC-By 1.0; database DOI 10.13026/C26C7D",
            "Goldberger AL et al. PhysioBank, PhysioToolkit, and PhysioNet. Circulation 2000;101(23):e215-e220"]}
