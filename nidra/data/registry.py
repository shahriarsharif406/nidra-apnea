"""Single entry point that decides where data come from and stamps ``data_source``.

``data_source = "physionet"`` is set ONLY when ``<root>/.nidra_verified.json`` exists (written by
scripts/download_data.py after SHA-256 verification against PhysioNet's SHA256SUMS.txt) AND the config says
``data.source: physionet``. Otherwise the synthetic generator is used and ``data_source = "synthetic"``.
There is no path by which synthetic data can be labelled "physionet".
"""
from __future__ import annotations

import functools
import hashlib
import json
import logging
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

from nidra.data.types import Recording

log = logging.getLogger(__name__)
STAMP_NAME = ".nidra_verified.json"
DATASET_KEYS = {"apnea-ecg": "apnea_ecg", "ucddb": "ucddb"}


class DataNotAvailableError(RuntimeError):
    """PhysioNet data requested but not downloaded/verified. Message tells the user the exact command."""


def is_verified(root: str | Path) -> bool:
    """True iff ``root/.nidra_verified.json`` exists, its "ok" field is true, AND the folder still matches it:
    the stamp's ``sha256sums_sha256`` equals the SHA-256 of ``root/SHA256SUMS.txt``, every data file the loaders
    read (RECORDS, additional-information.txt, *.hea/.dat/.apn/.rec, *_respevt.txt, *_stage.txt) is listed in
    SHA256SUMS.txt, and every listed file present on disk has the listed SHA-256.

    (Review fix: a hand-written ``{"ok": true}`` used to be enough to label synthetic files "physionet".)
    The full re-hash runs once per process per stamp/sums version (cached)."""
    root = Path(root)
    stamp, sums = root / STAMP_NAME, root / "SHA256SUMS.txt"
    if not stamp.exists() or not sums.exists():
        return False
    try:
        key = (str(root.resolve()), stamp.stat().st_mtime_ns, sums.stat().st_mtime_ns)
    except OSError:
        return False
    return _verify_folder(*key)


_DATA_PATTERNS = ("RECORDS", "additional-information.txt", "*.hea", "*.dat", "*.apn", "*.rec", "*_respevt.txt",
                  "*_stage.txt")


@functools.lru_cache(maxsize=8)
def _verify_folder(root_str: str, _stamp_mtime: int, _sums_mtime: int) -> bool:
    """Re-check a stamped folder against its SHA256SUMS.txt (see is_verified). Logs the first reason on failure."""
    root = Path(root_str)
    try:
        meta = json.loads((root / STAMP_NAME).read_text())
        sums_text = (root / "SHA256SUMS.txt").read_text(encoding="utf-8", errors="replace")
    except (json.JSONDecodeError, OSError):
        return False
    if not meta.get("ok"):
        return False
    if meta.get("sha256sums_sha256") != hashlib.sha256(sums_text.encode("utf-8")).hexdigest():
        log.error("%s: stamp does not match SHA256SUMS.txt (stamp not written by download_data.py?)", root)
        return False
    listed: dict[str, str] = {}
    for line in sums_text.splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) == 2 and len(parts[0]) == 64:
            listed[parts[1].lstrip("*").strip()] = parts[0].lower()
    # Files PhysioNet omits from SHA256SUMS.txt (x01-x35.apn): hashed by download_data.py into UNLISTED_SHA256.txt,
    # whose own hash is bound into the stamp so a hand-edited manifest does not verify.
    um = root / "UNLISTED_SHA256.txt"
    if um.exists():
        um_text = um.read_text(encoding="utf-8")
        if meta.get("unlisted_sha256_sha256") != hashlib.sha256(um_text.encode("utf-8")).hexdigest():
            log.error("%s: UNLISTED_SHA256.txt does not match the stamp", root)
            return False
        for line in um_text.splitlines():
            parts = line.strip().split(None, 1)
            if len(parts) == 2 and len(parts[0]) == 64 and not line.startswith("#"):
                listed.setdefault(parts[1].strip(), parts[0].lower())
    data_files = sorted({p for pat in _DATA_PATTERNS for p in root.glob(pat) if p.is_file()})
    if not data_files:
        return False
    for p in data_files:
        rel = p.relative_to(root).as_posix()
        if rel not in listed:
            log.error("%s: %s is not listed in SHA256SUMS.txt", root, rel)
            return False
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            while chunk := fh.read(1 << 20):
                h.update(chunk)
        if h.hexdigest() != listed[rel]:
            log.error("%s: checksum mismatch for %s", root, rel)
            return False
    return True


def iter_recordings(dataset: str, cfg: dict[str, Any], limit: int | None = None) -> Iterator[Recording]:
    """Yield Recordings for ``dataset`` in {"apnea-ecg", "ucddb"}.

    cfg["data"]["source"] == "physionet": require is_verified(cfg["data"]["<dataset>_root"]) else raise
    DataNotAvailableError("run: python scripts/download_data.py --dataset ...").
    cfg["data"]["source"] == "synthetic": generate with nidra.data.synthetic using cfg["synthetic"]:
    record ids = cfg["synthetic"][<dataset key>]["records"] (they mimic real names so L2 and subject rules are
    exercised; the synthetic root is separate from data/<dataset>), ``repeat_subject_pairs`` share beat shape +
    demographics, per-record apnea fraction drawn from ``apnea_minute_fraction_range`` with seed cfg["seed"].
    Files are written to cfg["data"]["<dataset>_root"] and re-read through the SAME loaders as real data, so the
    loaders are exercised in smoke tests. Every Recording gets data_source="synthetic".
    ``limit``: first N records (debugging only; recorded in the envelope by callers).
    """
    if dataset not in DATASET_KEYS:
        raise ValueError(f"unknown dataset {dataset!r}; expected one of {sorted(DATASET_KEYS)}")
    key = DATASET_KEYS[dataset]
    root = Path(cfg["data"][f"{key}_root"])
    ids: list[str]
    if cfg["data"]["source"] == "physionet":
        if not is_verified(root):
            raise DataNotAvailableError(
                f"{dataset} is not downloaded/verified under {root}. Run: "
                f"python scripts/download_data.py --dataset {dataset} --out {root}")
        loader, ids = _loader_for(dataset, root)
        source = "physionet"
    else:
        if (root / STAMP_NAME).exists():  # any stamp, valid or not: never overwrite a (possibly real) data folder
            raise RuntimeError(f"refusing to write synthetic files into verified PhysioNet folder {root}")
        ids, loader = _write_synthetic(dataset, cfg, root), _loader_for(dataset, root)[0]
        source = "synthetic"
    limit = limit if limit is not None else cfg["data"].get("limit_records")
    for rid in ids[:limit] if limit else ids:
        yield loader(root, rid, source)


def load_recording(dataset: str, record_id: str, cfg: dict[str, Any]) -> Recording:
    """One recording by id, through the same checks as iter_recordings (verified PhysioNet files, or the
    synthetic files written by a previous run; they are regenerated if absent)."""
    key = DATASET_KEYS[dataset]
    root = Path(cfg["data"][f"{key}_root"])
    loader, ids = _loader_for(dataset, root) if root.exists() else (None, [])
    if cfg["data"]["source"] == "physionet":
        if not is_verified(root):
            raise DataNotAvailableError(f"run: python scripts/download_data.py --dataset {dataset} --out {root}")
        source = "physionet"
    else:
        if record_id not in ids:
            ids, loader = _write_synthetic(dataset, cfg, root), _loader_for(dataset, root)[0]
        source = "synthetic"
    return loader(root, record_id, source)


def _loader_for(dataset: str, root: Path):
    """(load_record function, list of record ids present) for the real on-disk layout."""
    if dataset == "apnea-ecg":
        from nidra.data import apnea_ecg as mod
    else:
        from nidra.data import ucddb as mod
    return mod.load_record, mod.list_records(root)


def _write_synthetic(dataset: str, cfg: dict[str, Any], root: Path) -> list[str]:
    """Generate the configured synthetic records and write them in the real on-disk format; return their ids.

    Records named in ``repeat_subject_pairs`` share a ``person_seed`` (same beat shape + demographics); every
    other record is its own person. The per-record apnea fraction is drawn from ``apnea_minute_fraction_range``
    using cfg["seed"].
    """
    from nidra.data import synthetic

    syn = cfg["synthetic"]
    spec = syn[DATASET_KEYS[dataset]]
    seed = int(cfg["seed"])
    lo, hi = syn["apnea_minute_fraction_range"]
    rng = np.random.default_rng(seed)
    person_of: dict[str, int] = {}
    for pair in spec.get("repeat_subject_pairs", []):
        for rid in pair:
            person_of[rid] = seed * 1000 + hash_id(pair[0])
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    style = "apnea-ecg" if dataset == "apnea-ecg" else "ucddb"
    written = []
    for rid in spec["records"]:
        frac = float(rng.uniform(lo, hi))
        rec = synthetic.generate_recording(
            rid, seed, hours=float(spec["hours"]), apnea_minute_fraction=frac,
            noisy_minute_fraction=float(syn["noisy_minute_fraction"]), style=style,
            person_seed=person_of.get(rid, seed * 1000 + hash_id(rid)))
        (synthetic.write_apnea_ecg_like if style == "apnea-ecg" else synthetic.write_ucddb_like)(rec, root)
        written.append(rid)
    return sorted(written)


def hash_id(record_id: str) -> int:
    """Stable small integer from a record id (crc32), used to derive per-person seeds."""
    import zlib

    return zlib.crc32(record_id.encode()) % 100000
