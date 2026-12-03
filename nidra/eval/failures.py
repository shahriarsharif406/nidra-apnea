"""Case-level failure listing (EVAL_PROTOCOL §11: F1–F4)."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

F2_ERROR_AHI = 15.0   # events/h
F4_ACCURACY = 0.60

FAILURE_CODES = {
    "F1": "severity crosses the AHI-15 boundary",
    "F2": "|AHI error| > 15 events/h",
    "F3": "insufficient signal (>30% minutes abstained)",
    "F4": "per-record minute accuracy < 0.60 (Apnea-ECG, H1)",
}


def find_failures(per_record: pd.DataFrame, cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """per_record columns: dataset, record_id, protocol, ahi_ref, ahi_hat, coverage, status, minute_accuracy.
    Returns list of {"record_id", "dataset", "protocol", "codes": [...], "direction": "false_reassurance" |
    "false_alarm" | null, "ahi_ref", "ahi_hat", "explanation": ""}. ``explanation`` is left empty here and
    filled by a human-written results/failure_notes.yaml (keyed by record_id) — do NOT auto-generate prose.
    Sorted: false_reassurance first (the harm that matters most for screening)."""
    edge = float(cfg["ahi"]["severity_edges"][1])
    cases = []
    for row in per_record.itertuples(index=False):
        ref, hat = _num(row.ahi_ref), _num(row.ahi_hat)
        codes: list[str] = []
        direction = None
        scored = row.status == "ok" and ref is not None and hat is not None
        if scored and (ref >= edge) != (hat >= edge):
            codes.append("F1")
            direction = "false_reassurance" if ref >= edge else "false_alarm"
        if scored and abs(hat - ref) > F2_ERROR_AHI:
            codes.append("F2")
        if row.status == "insufficient_signal":
            codes.append("F3")
        acc = _num(row.minute_accuracy)
        if row.dataset == "apnea-ecg" and row.protocol == "H1" and acc is not None and acc < F4_ACCURACY:
            codes.append("F4")
        if codes:
            cases.append({"record_id": row.record_id, "dataset": row.dataset, "protocol": row.protocol,
                          "codes": codes, "direction": direction, "ahi_ref": ref, "ahi_hat": hat,
                          "explanation": ""})
    rank = {"false_reassurance": 0, "false_alarm": 1, None: 2}
    return sorted(cases, key=lambda c: (rank[c["direction"]], c["record_id"]))


def _num(x: Any) -> float | None:
    """float, or None for NaN/None."""
    return None if x is None or (isinstance(x, float) and math.isnan(x)) or pd.isna(x) else float(x)


def merge_failure_notes(cases: list[dict[str, Any]], notes_path: str | Path) -> list[dict[str, Any]]:
    """Fill ``explanation`` from the human-written YAML (record_id -> one line). Missing file -> unchanged."""
    path = Path(notes_path)
    if not path.exists():
        return cases
    notes = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    for case in cases:
        case["explanation"] = str(notes.get(case["record_id"], case["explanation"]))
    return cases
