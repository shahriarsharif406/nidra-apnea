"""Score one WFDB or EDF recording with the saved final model (for a stranger who wants to try their own
file). Research use only; prints the screening disclaimer.

    python -m nidra.predict --model results/models/final_M2.joblib --wfdb data/apnea-ecg/a01
    python -m nidra.predict --model results/models/final_M2.joblib --edf night.edf --channel ECG
Outputs a per-minute CSV (minute, p, abstain, sqi) and a JSON summary (AMI, AHI estimate with the mapping
used, coverage, status) next to --out.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from nidra.data.types import Recording
from nidra.eval.ahi import estimate_ami
from nidra.features.build import build_feature_table, normalize_per_record
from nidra.signal.quality import record_insufficient

DISCLAIMER = ("Research prototype for screening/triage. NOT a diagnosis and NOT a medical device. Evaluated only on "
              "adult sleep-clinic ECG from two public cohorts; do not use for decisions about care.")
MIN_HOURS = 2.0


def _load(args: argparse.Namespace) -> Recording:
    """Single-lead Recording (data_source "user") from a WFDB record base path or an EDF file."""
    if args.wfdb:
        import wfdb

        rec = wfdb.rdrecord(args.wfdb, channels=[0])
        return Recording(Path(args.wfdb).name, "user", "user", np.asarray(rec.p_signal[:, 0], dtype=np.float32), float(rec.fs))
    from nidra.data.ucddb import read_edf_channel

    sig, fs, start, _ = read_edf_channel(args.edf, args.channel)
    return Recording(Path(args.edf).stem, "user", "user", sig, fs, start_time=start)


def main(argv: list[str] | None = None) -> int:
    """Load model bundle, build a Recording (data_source "user"), build_feature_table, normalize_per_record,
    predict, summarise. Refuse recordings shorter than 2 h ("too short to estimate AHI")."""
    ap = argparse.ArgumentParser(description="Score one ECG recording (research use only)")
    ap.add_argument("--model", required=True)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--wfdb", help="WFDB record path without extension (channel 0 is used)")
    src.add_argument("--edf", help="EDF file")
    ap.add_argument("--channel", default="ECG", help="EDF channel label substring")
    ap.add_argument("--out", default="nidra_prediction", help="output prefix")
    args = ap.parse_args(argv)
    print(DISCLAIMER)
    import joblib

    bundle = joblib.load(args.model)
    cfg = bundle["config"]
    rec = _load(args)
    hours = len(rec.ecg) / rec.fs / 3600
    if hours < MIN_HOURS:
        print(f"too short to estimate AHI: {hours:.1f} h recorded, at least {MIN_HOURS:.0f} h needed")
        return 2
    df, _ = build_feature_table(rec, cfg)
    df = normalize_per_record(df, bundle["feature_names"])
    p = bundle["model"].predict_proba(df[bundle["feature_names"]].to_numpy(dtype=float))
    thr, abstain = bundle["threshold"], df["abstain"].to_numpy()
    est = estimate_ami(p, thr, abstain)
    insufficient = record_insufficient(abstain, cfg["quality"]["record_max_abstain_fraction"]) or not np.isfinite(est["ami"])
    m = bundle.get("mapping", {"a": 1.0, "b": 0.0, "source": "identity"})
    summary = {"record": rec.record_id, "hours": hours, "status": "insufficient_signal" if insufficient else "ok",
               "coverage": est["coverage"], "ami_apnea_min_per_h": None if insufficient else est["ami"],
               "ahi_estimate_events_per_h": None if insufficient else max(m["a"] * est["ami"] + m["b"], 0.0),
               "mapping": m, "threshold": thr, "disclaimer": DISCLAIMER}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"minute": df["minute"], "p": p, "abstain": abstain.astype(int), "sqi": df["sqi"]}).to_csv(
        f"{out}_minutes.csv", index=False)
    Path(f"{out}_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "disclaimer"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
