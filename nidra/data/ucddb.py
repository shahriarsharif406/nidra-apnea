"""PhysioNet UCDDB loader (https://physionet.org/content/ucddb/1.0.0/) — external validation only.

Files per record NNN (numbers from the RECORDS file, not contiguous) [UNVERIFIED U3–U6]:
  ucddbNNN.rec          EDF (European Data Format) with several PSG channels incl. ECG
  ucddbNNN_respevt.txt  respiratory events: clock time, type, duration, ...
  ucddbNNN_stage.txt    one stage code per 30-s epoch
Only the ECG channel is model input. Events and stages are used ONLY to build reference labels.
"""
from __future__ import annotations

import datetime as dt
import logging
import re
from collections import Counter
from pathlib import Path

import numpy as np

from nidra.data.types import RespEvent, Recording

log = logging.getLogger(__name__)

DATASET = "ucddb"
# Raw event type strings that were not in EVENT_TYPE_MAP, with counts (read by scripts/verify_data.py, U5).
UNKNOWN_EVENT_TYPES: Counter = Counter()
_TIME_RE = re.compile(r"^\d{1,2}:\d{2}:\d{2}$")

# Raw UCDDB event type -> normalised kind. Anything not listed -> "other" (not counted in AHI).
# [UNVERIFIED U5] verify_data.py prints every distinct raw type; extend this map, never guess silently.
EVENT_TYPE_MAP: dict[str, str] = {
    "APNEA-O": "apnea_obstructive", "APNEA-C": "apnea_central", "APNEA-M": "apnea_mixed",
    "APNEA": "apnea_unspecified",
    "HYP-O": "hypopnea_obstructive", "HYP-C": "hypopnea_central", "HYP-M": "hypopnea_mixed",
    "HYP": "hypopnea_unspecified",
}

# Raw UCDDB stage code -> normalised code (nidra.data.types). [UNVERIFIED U6] confirm from docs page.
STAGE_CODE_MAP: dict[int, int] = {0: 0, 1: 4, 2: 1, 3: 2, 4: 3, 5: 3, 6: -1, 7: -1, 8: -1}


def list_records(root: str | Path) -> list[str]:
    """Read ``root/RECORDS`` (one id per line, e.g. "ucddb002"); keep ids whose .rec, _respevt.txt and
    _stage.txt all exist. Sorted."""
    root = Path(root)
    rec_file = root / "RECORDS"
    if not rec_file.exists():
        raise FileNotFoundError(f"{rec_file} missing - run scripts/download_data.py --dataset ucddb")
    # RECORDS lists file names (ucddb002.rec, ucddb002_lifecard.edf, ...), so reduce each line to its record id.
    import re
    ids = sorted({m.group(0) for ln in rec_file.read_text().splitlines() if (m := re.match(r"(?:syn_)?ucddb\d+", ln.strip()))})
    ok = [i for i in ids if all((root / f).exists() for f in (f"{i}.rec", f"{i}_respevt.txt", f"{i}_stage.txt"))]
    return sorted(ok)


def read_edf_channel(path: str | Path, channel_substr: str = "ECG") -> tuple[np.ndarray, float, dt.datetime, str]:
    """Read one channel from an EDF file.

    Implementation (deviation from the skeleton, see BUILD_LOG): always the in-house minimal EDF reader
    ``_read_edf_minimal`` (header: 256 bytes + 256*ns bytes; int16 little-endian records;
    physical = (digital - dmin) * (pmax - pmin) / (dmax - dmin) + pmin). ``wfdb.io.convert.edf.read_edf`` is a
    converter that writes WFDB files to disk and can resample channels, so it is not used.
    Channel = first label containing ``channel_substr`` (case-insensitive). Raise ValueError listing all
    labels if none or more than one match without an exact "ECG" label.

    Returns (signal float32 in physical units converted to mV if the unit is uV, fs Hz, start datetime from
    header date+time, channel label).
    """
    labels, fs_list, signals, units, start = _read_edf_minimal(path)
    wanted = channel_substr.lower()
    hits = [i for i, lab in enumerate(labels) if wanted in lab.lower()]
    exact = [i for i in hits if labels[i].strip().lower() == wanted]
    if len(exact) == 1:
        idx = exact[0]
    elif len(hits) == 1:
        idx = hits[0]
    else:
        raise ValueError(f"{path}: need exactly one channel containing {channel_substr!r}; labels = {labels}")
    sig = signals[idx].astype(np.float32)
    if units[idx].strip().lower() in ("uv", "\u00b5v"):
        sig = sig / 1000.0
    return sig, float(fs_list[idx]), start, labels[idx].strip()


def read_edf_header(path: str | Path) -> dict:
    """EDF header only (cheap, for verify_data): labels, units, samples per record, record count/length, start.

    Returns {"labels", "units", "fs" (Hz per channel), "n_records", "record_s", "start", "header_bytes",
    "pmin", "pmax", "dmin", "dmax", "spr"}.
    """
    with open(path, "rb") as fh:
        head = fh.read(256)
        ns = int(head[252:256].decode("ascii").strip())
        head += fh.read(256 * ns)
    return _parse_edf_header(head)


def _parse_edf_header(raw: bytes) -> dict:
    """Decode the fixed 256-byte header plus the 256*ns per-signal block of an EDF file."""
    if len(raw) < 256:
        raise ValueError("too short to be an EDF file")
    ns = int(raw[252:256].decode("ascii").strip())
    ascii_ = lambda a, b: raw[a:b].decode("latin-1")  # noqa: E731
    day, month, year = (int(x) for x in ascii_(168, 176).strip().split("."))
    hh, mm, ss = (int(x) for x in ascii_(176, 184).strip().split("."))
    start = dt.datetime(1900 + year if year >= 85 else 2000 + year, month, day, hh, mm, ss)
    record_s = float(ascii_(244, 252).strip())

    def field(width: int, block_offset: int) -> list[str]:
        return [ascii_(256 + block_offset + i * width, 256 + block_offset + (i + 1) * width).strip() for i in range(ns)]

    off = 16 * ns + 80 * ns + 8 * ns            # after labels, transducers, physical dimensions
    spr = [int(x) for x in field(8, off + 32 * ns + 80 * ns)]
    return {"labels": field(16, 0), "units": field(8, 16 * ns + 80 * ns), "ns": ns, "start": start,
            "header_bytes": int(ascii_(184, 192).strip()), "n_records": int(ascii_(236, 244).strip()),
            "record_s": record_s, "pmin": [float(x) for x in field(8, off)],
            "pmax": [float(x) for x in field(8, off + 8 * ns)], "dmin": [float(x) for x in field(8, off + 16 * ns)],
            "dmax": [float(x) for x in field(8, off + 24 * ns)], "spr": spr, "fs": [v / record_s for v in spr]}


def _read_edf_minimal(path: str | Path) -> tuple[list[str], list[float], list[np.ndarray], list[str], dt.datetime]:
    """Minimal EDF reader: returns (labels, fs per channel, signals in physical units, units, start datetime).
    Must handle EDF 'dd.mm.yy' / 'hh.mm.ss' header fields (year 85–99 -> 19xx, else 20xx)."""
    raw = Path(path).read_bytes()
    h = _parse_edf_header(raw)
    spr, total = h["spr"], sum(h["spr"])
    data = np.frombuffer(raw, dtype="<i2", offset=h["header_bytes"])
    n_records = h["n_records"]
    if n_records < 0 or n_records * total > len(data):  # unknown or truncated record count
        n_records = len(data) // total
    data = data[:n_records * total].reshape(n_records, total)
    signals, pos = [], 0
    for i in range(h["ns"]):
        digital = data[:, pos:pos + spr[i]].reshape(-1).astype(np.float64)
        span = h["dmax"][i] - h["dmin"][i]
        scale = (h["pmax"][i] - h["pmin"][i]) / span if span else 1.0
        signals.append((digital - h["dmin"][i]) * scale + h["pmin"][i])
        pos += spr[i]
    keep = [i for i, lab in enumerate(h["labels"]) if "annotation" not in lab.lower()]  # drop EDF+ annotation channels
    return ([h["labels"][i] for i in keep], [h["fs"][i] for i in keep], [signals[i] for i in keep],
            [h["units"][i] for i in keep], h["start"])


def parse_respevt(path: str | Path, start: dt.datetime) -> list[RespEvent]:
    """Parse ``_respevt.txt``.

    Tolerant: skip header/blank lines; a data line starts with a clock time HH:MM:SS. Columns are
    whitespace-separated; take time, type (first token matching EVENT_TYPE_MAP keys or other alpha token), and
    duration in seconds (first numeric token after the type). onset_s = (clock - start.time) in seconds, adding
    86400 when the clock time is earlier than start (midnight wrap). Unknown type -> kind "other" and is
    collected in a module-level counter for verify_data.py. Raise ValueError if no line parses.
    """
    events: list[RespEvent] = []
    start_s = start.hour * 3600 + start.minute * 60 + start.second
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        tokens = line.replace(",", " ").split()
        if len(tokens) < 3 or not _TIME_RE.match(tokens[0]):
            continue
        h, m, s = (int(x) for x in tokens[0].split(":"))
        type_idx = next((i for i, t in enumerate(tokens[1:], 1) if t.upper() in EVENT_TYPE_MAP), None)
        if type_idx is None:
            type_idx = next((i for i, t in enumerate(tokens[1:], 1) if re.search("[A-Za-z]", t)), None)
        if type_idx is None:
            continue
        raw_type = tokens[type_idx]
        duration = next((float(t) for t in tokens[type_idx + 1:] if re.fullmatch(r"\d+(\.\d+)?", t)), None)
        if duration is None:
            continue
        onset = h * 3600 + m * 60 + s - start_s
        if onset < 0:
            onset += 86400  # recording crossed midnight
        kind = EVENT_TYPE_MAP.get(raw_type.upper())
        if kind is None:
            UNKNOWN_EVENT_TYPES[raw_type] += 1
            kind = "other"
        events.append(RespEvent(float(onset), duration, kind, raw_type))  # type: ignore[arg-type]
    if not events:
        raise ValueError(f"{path}: no parsable event lines (expected 'HH:MM:SS TYPE DURATION')")
    return sorted(events, key=lambda e: e.onset_s)


def parse_stages(path: str | Path) -> np.ndarray:
    """One integer per line (ignore blanks/non-numeric) -> mapped through STAGE_CODE_MAP (unknown -> -1);
    int8 array, one entry per 30-s epoch."""
    codes = []
    for line in Path(path).read_text().splitlines():
        token = line.strip().split()[0] if line.strip() else ""
        if token.lstrip("-").isdigit():
            codes.append(STAGE_CODE_MAP.get(int(token), -1))
    return np.asarray(codes, dtype=np.int8)


def load_record(root: str | Path, record_id: str, data_source: str) -> Recording:
    """Assemble a Recording: ECG (native fs, typically 128 Hz [UNVERIFIED U4]), events, stages,
    minute_labels from ``nidra.eval.ahi.events_to_minute_labels`` (EVAL_PROTOCOL §3), and
    meta {"ecg_channel_label", "n_unknown_event_types", "lead_note": "UCDDB modified V2 (docs)"}.
    Truncate stages/labels to the ECG length; log any mismatch > 2 epochs."""
    from nidra.eval.ahi import events_to_minute_labels

    root = Path(root)
    ecg, fs, start, label = read_edf_channel(root / f"{record_id}.rec")
    events = parse_respevt(root / f"{record_id}_respevt.txt", start)
    stages = parse_stages(root / f"{record_id}_stage.txt")
    n_min = int(len(ecg) // int(round(60 * fs)))
    epochs_expected = int(len(ecg) / fs // 30)
    if abs(len(stages) - epochs_expected) > 2:
        log.warning("%s: %d stage epochs vs %d expected from ECG length", record_id, len(stages), epochs_expected)
    stages = stages[:epochs_expected]
    n_unknown = sum(1 for e in events if e.kind == "other")
    meta = {"ecg_channel_label": label, "n_unknown_event_types": n_unknown, "lead_note": "UCDDB modified V2 (docs)"}
    return Recording(record_id=record_id, dataset=DATASET, data_source=data_source, ecg=ecg, fs=fs,
                     start_time=start, minute_labels=events_to_minute_labels(events, n_min), events=events,
                     stages=stages, meta=meta)
