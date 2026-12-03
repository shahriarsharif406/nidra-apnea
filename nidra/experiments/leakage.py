"""Leaky vs honest evaluation on Apnea-ECG: L1, L2, H1 (M2), H1 with record-level groups (sensitivity),
plus model comparison B0/B1/M1/M2 under H1.

Both functions expect the normalised feature table to carry a ``group`` column (see
``nidra.experiments.common.attach_groups``); the subject groups come from the ``subjects`` stage.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from nidra.eval.bootstrap import paired_gap_bootstrap, paired_gap_bootstrap_multi
from nidra.eval.metrics import minute_metrics
from nidra.eval.splits import split_H1_grouped, split_L1_random_minutes, split_L2_official
from nidra.experiments.common import run_cv, summarise_oof
from nidra.provenance import make_envelope, nan_to_none, write_result

log = logging.getLogger(__name__)
GAP_METRICS = ["auroc", "accuracy", "sensitivity", "specificity"]


def _gap_stats(d: pd.DataFrame) -> dict[str, float]:
    """The four headline minute metrics (non-abstained minutes) used for the leakage gaps."""
    m = minute_metrics(d["label"].to_numpy(), d["p"].to_numpy(), d["threshold"].to_numpy(),
                       d["abstain"].to_numpy(), "exclude")
    return {k: m[k] for k in GAP_METRICS}


def _run_h1(df: pd.DataFrame, cfg: dict[str, Any], model_id: str, group_col: str, protocol: str) -> pd.DataFrame:
    """H1 over all repeats: seed + repeat decides how groups are shuffled into folds and the model seed."""
    ev, seed = cfg["eval"], cfg["seed"]
    parts = []
    for r in range(ev["repeats"]):
        splits = split_H1_grouped(df, group_col, ev["outer_folds"], seed + r, ev["stratify_apnea_fraction"])
        parts.append(run_cv(df, splits, model_id, cfg, seed + r, group_col, protocol, repeat=r))
    oof = pd.concat(parts, ignore_index=True)
    for r in range(ev["repeats"]):  # every row is tested exactly once per repeat
        assert len(oof[oof["repeat"] == r]) == len(df)
    return oof


def run_leakage_study(df: pd.DataFrame, cfg: dict[str, Any], results_dir: str | Path) -> dict[str, Any]:
    """Writes:
      results/leakage.json  payload {"protocols": {L1, L2, H1, H1_record}: summarise_oof(...),
                                     "gaps": {"L1-H1": {metric: paired CI}, "L2-H1": {...}},
                                     "n_records", "n_minutes", "deviations": [...]}
      results/oof_apnea_ecg_<protocol>.csv.gz for each protocol (M2).
    L2-H1 gap is paired over the x records only (the records both protocols test).
    Returns the payload."""
    ev, seed = cfg["eval"], cfg["seed"]
    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wanted = ev["protocols"]
    oofs: dict[str, pd.DataFrame] = {}
    deviations: list[str] = []
    if "L1" in wanted:
        oofs["L1"] = run_cv(df, split_L1_random_minutes(df, ev["outer_folds"], seed), "M2", cfg, seed,
                            "record_id", "L1")
    if "L2" in wanted:
        try:
            oofs["L2"] = run_cv(df, split_L2_official(df), "M2", cfg, seed, "group", "L2")
        except ValueError as exc:
            deviations.append(f"L2 skipped: {exc}")
            log.warning("L2 skipped: %s", exc)
    if "H1" in wanted:
        oofs["H1"] = _run_h1(df, cfg, "M2", "group", "H1")
    if "H1_record" in wanted:
        oofs["H1_record"] = _run_h1(df, cfg, "M2", "record_id", "H1_record")

    protocols = {}
    for name, oof in oofs.items():
        protocols[name] = summarise_oof(oof, "group", cfg, seed)
        protocols[name]["oof_file"] = f"oof_apnea_ecg_{name}.csv.gz"
        oof.to_csv(out_dir / f"oof_apnea_ecg_{name}.csv.gz", index=False)

    gaps: dict[str, Any] = {}
    if "H1" in oofs:
        h1_first = oofs["H1"][oofs["H1"]["repeat"] == 0]
        if "L1" in oofs:
            gaps["L1-H1"] = paired_gap_bootstrap_multi(oofs["L1"], h1_first, "group", _gap_stats,
                                                       ev["bootstrap_B"], seed, ev["alpha"])
        if "L2" in oofs:
            x_only = h1_first[h1_first["record_id"].str.startswith("x")]
            gaps["L2-H1"] = paired_gap_bootstrap_multi(oofs["L2"], x_only, "group", _gap_stats,
                                                       ev["bootstrap_B"], seed, ev["alpha"])
    payload = {
        "protocols": protocols, "gaps": gaps, "n_records": int(df["record_id"].nunique()),
        "n_minutes": int((df["label"] >= 0).sum()), "n_subject_groups": int(df["group"].nunique()),
        "deviations": deviations,
    }
    envelope = make_envelope(cfg, "apnea-ecg", df["data_source"].iloc[0])
    write_result(out_dir / "leakage.json", nan_to_none(payload), envelope)
    return payload


def _criteria(h1_m2: dict[str, Any], gap_vs_b1: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    """EVAL_PROTOCOL §11 minute-level bars as MET / NOT MET / NOT EVALUATED with the numbers used."""
    crit = cfg["criteria"]

    def status(ok: bool | None) -> str:
        return "NOT EVALUATED" if ok is None else ("MET" if ok else "NOT MET")

    lo = h1_m2["metrics"]["exclude"]["auroc"]["lo"]
    ece_v = h1_m2["metrics"]["exclude"]["ece"]["point"]
    gap_lo, gap_hi = gap_vs_b1["lo"], gap_vs_b1["hi"]
    finite = lambda *v: all(np.isfinite(x) for x in v)  # noqa: E731
    return {
        "C1": {"text": f"H1 M2 minute AUROC 95% CI lower bound >= {crit['minute_auroc_ci_lo_min']}",
               "value": lo, "threshold": crit["minute_auroc_ci_lo_min"],
               "status": status(lo >= crit["minute_auroc_ci_lo_min"] if finite(lo) else None)},
        "C3": {"text": f"H1 M2 ECE <= {crit['ece_max']}", "value": ece_v, "threshold": crit["ece_max"],
               "status": status(ece_v <= crit["ece_max"] if finite(ece_v) else None)},
        "C4": {"text": "H1 M2 - B1 AUROC gap: 95% CI excludes 0", "value": gap_vs_b1["point"],
               "ci": [gap_lo, gap_hi],
               "status": status((gap_lo > 0 or gap_hi < 0) if finite(gap_lo, gap_hi) else None)},
    }


def run_model_comparison(df: pd.DataFrame, cfg: dict[str, Any], results_dir: str | Path) -> dict[str, Any]:
    """H1 (conservative groups, all repeats) for B0, B1, M1, M2 -> results/h1_models.json payload
    {"models": {id: summarise_oof}, "gaps_vs_B1": {id: paired AUROC gap CI}, "criteria": {...}} where criteria
    evaluates EVAL_PROTOCOL §11 minute-level bars (MET/NOT MET with the numbers used)."""
    ev, seed = cfg["eval"], cfg["seed"]
    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ids = cfg["models"]["compare"]
    oofs = {m: _run_h1(df, cfg, m, "group", "H1") for m in ids}
    models = {m: summarise_oof(oof, "group", cfg, seed) for m, oof in oofs.items()}
    first = {m: o[o["repeat"] == 0] for m, o in oofs.items()}
    gaps = {}
    for m in ids:
        if m != "B1" and "B1" in first:
            gaps[m] = paired_gap_bootstrap(
                first[m], first["B1"], "group",
                lambda d: minute_metrics(d["label"].to_numpy(), d["p"].to_numpy(), d["threshold"].to_numpy(),
                                         d["abstain"].to_numpy(), "exclude")["auroc"],
                ev["bootstrap_B"], seed, ev["alpha"])
    primary = cfg["models"]["primary"]
    payload = {"models": models, "gaps_vs_B1": gaps,
               "criteria": _criteria(models[primary], gaps[primary], cfg) if primary in gaps else {}}
    envelope = make_envelope(cfg, "apnea-ecg", df["data_source"].iloc[0], protocol="H1")
    write_result(out_dir / "h1_models.json", nan_to_none(payload), envelope)
    return payload
