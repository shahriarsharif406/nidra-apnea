"""PhysioNet Apnea-ECG 1.0.0 loader (https://physionet.org/content/apnea-ecg/1.0.0/).

Facts used (see EVAL_PROTOCOL.md §2; [UNVERIFIED] until scripts/verify_data.py passes):
- records a01–a20, b01–b05, c01–c10 ("released"), x01–x35 ("withheld"); single ECG at 100 Hz.
- per-minute annotations in WFDB annotator "apn": symbol "A" = apnea minute, "N" = normal.
- shipped ".qrs" annotations contain errors -> NOT used.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd

from nidra.data.types import Recording

log = logging.getLogger(__name__)

DATASET = "apnea-ecg"
RELEASED = [f"a{i:02d}" for i in range(1, 21)] + [f"b{i:02d}" for i in range(1, 6)] + [f"c{i:02d}" for i in range(1, 11)]
WITHHELD = [f"x{i:02d}" for i in range(1, 36)]

_RECORD_RE = re.compile(r"^[A-Za-z_]*\d\d$")  # a01, x35, and synthetic ids such as syn_a01
# Header word (lower case) -> our column name. [UNVERIFIED U2] the real header wording is checked by verify_data.py.
_COLUMN_ALIASES = {"record": "record", "age": "age", "sex": "sex", "gender": "sex", "height": "height_cm",
                   "weight": "weight_kg", "ahi": "ahi_doc", "ai": "ai_doc", "hi": "hi_doc"}


def _parse_value(col: str, token: str):
    """Number for numeric columns, 'M'/'F' for sex, NaN for anything unparsable."""
    if col == "sex":
        return token.upper()[:1] if token.upper()[:1] in ("M", "F") else np.nan
    try:
        return float(token)
    except ValueError:
        return np.nan


def list_records(root: str | Path) -> list[str]:
    """Return the records present under ``root`` (a .hea and .dat must exist), sorted, restricted to
    RELEASED + WITHHELD (ignore the "er"/respiration variants such as a01er, and any *r records)."""
    root = Path(root)
    keep = set(RELEASED) | set(WITHHELD)
    present = {f.stem for f in root.glob("*.hea") if (root / f"{f.stem}.dat").exists()}
    return sorted(present & keep)


def load_additional_info(root: str | Path) -> pd.DataFrame:
    """Parse ``additional-information.txt`` into a DataFrame indexed by record_id.

    Columns (whatever exists; missing -> NaN): age, sex ("M"/"F"), height_cm, weight_kg, ahi_doc (if the
    file carries AHI — [UNVERIFIED U2]), ai_doc, hi_doc. Parse defensively: print the first 15 lines when the
    format does not match and return an empty frame rather than guessing.
    """
    path = Path(root) / "additional-information.txt"
    if not path.exists():
        log.warning("%s not found; no demographics available", path)
        return pd.DataFrame()
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    columns: list[str] = []
    rows: dict[str, dict] = {}
    for line in lines:
        tokens = line.replace(",", " ").split()
        lowered = [t.lower() for t in tokens]
        if "age" in lowered and "sex" in lowered:  # a header line (the file may hold several tables)
            columns = [_COLUMN_ALIASES.get(t, None) for t in lowered]
            first_is_id = lowered[0] in ("record", "recording", "id", "name")
            if not first_is_id:
                columns = [None] + columns  # header has no label for the id column
            continue
        if columns and tokens and _RECORD_RE.match(tokens[0]):
            row = {col: _parse_value(col, tok) for col, tok in zip(columns[1:], tokens[1:]) if col is not None}
            if any(pd.notna(v) for v in row.values()):
                rows[tokens[0]] = row
    if not rows:
        log.warning("additional-information.txt format not recognised; first 15 lines follow")
        for ln in lines[:15]:
            log.warning("  %s", ln)
        return pd.DataFrame()
    df = pd.DataFrame.from_dict(rows, orient="index")
    df.index.name = "record_id"
    return df


def load_record(root: str | Path, record_id: str, data_source: str) -> Recording:
    """Load one record with ``wfdb.rdrecord`` (channel 0) and ``wfdb.rdann(..., "apn")``.

    - ecg: float32 physical units (mV) from ``p_signal[:, 0]``.
    - minute_labels: array of length n_minutes; annotation at sample s labels minute s // (60*fs);
      "A"->1, "N"->0, missing minutes -> -1. Extra annotations beyond the signal are dropped (log count).
    - meta: row from load_additional_info if present, plus {"split": "released"|"withheld"}.
    - data_source is passed in by the registry (never inferred here).
    Raises FileNotFoundError if .hea/.dat missing; ``minute_labels`` is None if .apn missing (log a warning).
    """
    root = Path(root)
    hea, dat = root / f"{record_id}.hea", root / f"{record_id}.dat"
    if not hea.exists() or not dat.exists():
        raise FileNotFoundError(f"{hea} / {dat} missing")
    import wfdb

    rec = wfdb.rdrecord(str(root / record_id), channels=[0])
    fs = float(rec.fs)
    ecg = np.asarray(rec.p_signal[:, 0], dtype=np.float32)
    n_minutes = len(ecg) // int(round(60 * fs))
    labels = None
    if (root / f"{record_id}.apn").exists():
        ann = wfdb.rdann(str(root / record_id), "apn")
        labels = np.full(n_minutes, -1, dtype=np.int8)
        dropped = 0
        for sample, symbol in zip(ann.sample, ann.symbol):
            minute = int(sample // int(round(60 * fs)))
            if minute >= n_minutes or symbol not in ("A", "N"):
                dropped += 1
                continue
            labels[minute] = 1 if symbol == "A" else 0
        if dropped:
            log.info("%s: dropped %d annotations beyond the signal or with other symbols", record_id, dropped)
    else:
        log.warning("%s: no .apn annotation file; minute_labels is None", record_id)
    meta: dict = {"split": "released" if record_id in RELEASED else "withheld"}
    info = load_additional_info(root)
    if record_id in info.index:
        meta.update({k: v for k, v in info.loc[record_id].items() if pd.notna(v)})
    return Recording(record_id=record_id, dataset=DATASET, data_source=data_source, ecg=ecg, fs=fs,
                     minute_labels=labels, meta=meta)
