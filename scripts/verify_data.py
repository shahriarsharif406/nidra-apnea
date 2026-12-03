"""Check every [UNVERIFIED] fact in EVAL_PROTOCOL.md §2 against the downloaded data.

    python scripts/verify_data.py --config configs/default.yaml

Writes results/data_verification.json (with envelope): for each of U1..U7
{"id", "claim", "status": "held" | "failed" | "not_checkable", "observed": {...}}, e.g.
  U1: per record fs, n_signals, has .apn, n minutes labelled
  U2: columns found in additional-information.txt, which records covered, first 15 raw lines
  U3: UCDDB record count and ids
  U4: per UCDDB record: channel labels, ECG fs, units, start time
  U5: distinct raw event types with counts; 5 example lines; events with onset beyond recording end
  U6: distinct stage codes with counts; stage-length vs ECG-length mismatch in epochs
  U7: whether literature group members exist; template r between them vs unrelated pairs
Exit code 1 if any "failed" — the human must then update EVAL_PROTOCOL.md Deviations before running.
Exit code 2 if nothing could be checked (data not downloaded). The check logic lives in nidra/data/verify.py
(also called by ``python -m nidra.run_all`` stage "verify").
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

PASS, FAIL = "PASS", "FAIL"
LABEL = {"held": PASS, "failed": FAIL, "not_checkable": "SKIP"}


def write_verification(cfg: dict, results_dir: Path) -> list[dict]:
    """Run the checks and write results/data_verification.json; return the list of results."""
    from nidra.data.registry import is_verified
    from nidra.data.verify import run_verification
    from nidra.provenance import make_envelope, nan_to_none, write_result

    checks = run_verification(cfg)
    both = is_verified(cfg["data"]["apnea_ecg_root"]) and is_verified(cfg["data"]["ucddb_root"])
    # data_source says what was actually inspected: only a fully verified PhysioNet download counts as "physionet"
    source = "physionet" if cfg["data"]["source"] == "physionet" and both else "synthetic"
    envelope = make_envelope(cfg, ["apnea-ecg", "ucddb"], source)
    write_result(results_dir / "data_verification.json", nan_to_none({"checks": checks}), envelope)
    return checks


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify EVAL_PROTOCOL §2 facts U1-U7 against the data on disk")
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], help="override, e.g. data.apnea_ecg_root=/path")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    from nidra.config import load_config

    cfg = load_config(args.config, args.set)
    results_dir = Path(cfg["paths"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    checks = write_verification(cfg, results_dir)
    for c in checks:
        print(f"{LABEL[c['status']]:5} {c['id']}  {c['claim']}")
        if c["status"] == "failed":
            print(f"        observed: {str(c['observed'])[:300]}")
        if c["status"] == "not_checkable":
            print(f"        {c['observed']['reason']}")
    print(f"\nwritten: {results_dir / 'data_verification.json'}")
    if any(c["status"] == "failed" for c in checks):
        print("FAILED facts: update the parsers and add a line to EVAL_PROTOCOL.md 'Deviations' before the real run.")
        return 1
    return 2 if all(c["status"] == "not_checkable" for c in checks) else 0


if __name__ == "__main__":
    raise SystemExit(main())
