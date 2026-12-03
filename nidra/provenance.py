"""Provenance envelope for every result file, and the synthetic-data guard.

Every JSON in results/ and demo/data/ is ``{"envelope": {...}, "payload": {...}}`` (demo files put the envelope
at top level next to their fields; see docs/DATA_CONTRACT.md). Fields are fixed by
docs/schemas/envelope.schema.json.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from typing import Any, Literal

from nidra import __version__
from nidra.config import config_hash

DataSource = Literal["physionet", "synthetic"]
SCHEMA_VERSION = "1.0"
ENVELOPE_KEYS = ["schema_version", "nidra_version", "dataset", "data_source", "protocol", "git_commit", "git_dirty",
                 "seed", "config_hash", "config_path", "created_utc", "python", "packages"]


class SyntheticDataError(RuntimeError):
    """Raised when headline numbers are requested from non-PhysioNet results."""


def git_commit(repo_dir: str | Path = ".") -> tuple[str, bool]:
    """Return (commit SHA or "nogit", dirty flag) via ``git rev-parse HEAD`` / ``git status --porcelain``.

    Never raises: on any failure returns ("nogit", True).
    """
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo_dir, capture_output=True, text=True,
                             check=True, timeout=20).stdout.strip()
        status = subprocess.run(["git", "status", "--porcelain"], cwd=repo_dir, capture_output=True, text=True,
                                check=True, timeout=60).stdout
        return sha, bool(status.strip())
    except (OSError, subprocess.SubprocessError):
        return "nogit", True


def protocol_commit(repo_dir: str | Path | None = None) -> str:
    """Commit that last touched EVAL_PROTOCOL.md ("the commit where the protocol was frozen"), or "uncommitted"."""
    repo = Path(repo_dir) if repo_dir else Path(__file__).resolve().parents[1]
    try:
        out = subprocess.run(["git", "log", "-1", "--format=%H", "--", "EVAL_PROTOCOL.md"], cwd=repo,
                             capture_output=True, text=True, check=True, timeout=20).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "uncommitted"
    return out or "uncommitted"


def package_versions() -> dict[str, str]:
    """Versions (importlib.metadata) of: numpy, scipy, scikit-learn, pandas, lightgbm, neurokit2, wfdb,
    matplotlib, pyyaml. Missing package -> "absent"."""
    names = ["numpy", "scipy", "scikit-learn", "pandas", "lightgbm", "neurokit2", "wfdb", "matplotlib", "pyyaml"]
    out = {}
    for name in names:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = "absent"
    return out


def make_envelope(cfg: dict[str, Any], dataset: str | list[str], data_source: DataSource,
                  protocol: str | None = None) -> dict[str, Any]:
    """Build the envelope dict.

    Keys (all required): schema_version, nidra_version, dataset, data_source, protocol, git_commit, git_dirty,
    seed (cfg["seed"]), config_hash, config_path, created_utc (ISO-8601 'Z'), python, packages.
    ``data_source`` must be exactly "physionet" or "synthetic" (ValueError otherwise).
    """
    if data_source not in ("physionet", "synthetic"):
        raise ValueError(f"data_source must be 'physionet' or 'synthetic', got {data_source!r}")
    sha, dirty = git_commit(Path(__file__).resolve().parents[1])
    return {
        "schema_version": SCHEMA_VERSION,
        "nidra_version": __version__,
        "dataset": dataset,
        "data_source": data_source,
        "protocol": protocol,
        "git_commit": sha,
        "git_dirty": dirty,
        "seed": int(cfg["seed"]),
        "config_hash": config_hash(cfg),
        "config_path": cfg.get("_meta", {}).get("config_path", ""),
        "created_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "python": sys.version.split()[0],
        "packages": package_versions(),
    }


def write_result(path: str | Path, payload: dict[str, Any], envelope: dict[str, Any]) -> Path:
    """Write ``{"envelope": envelope, "payload": payload}`` as UTF-8 JSON (indent=1, allow_nan=False —
    NaN must be converted to None by the caller; raise ValueError if any remain). Creates parent dirs."""
    path = Path(path)
    try:
        text = json.dumps({"envelope": envelope, "payload": payload}, indent=1, allow_nan=False,
                          ensure_ascii=False, default=_json_default)
    except ValueError as exc:  # raised by allow_nan=False
        raise ValueError(f"{path.name}: payload contains NaN/Infinity; convert to None first") from exc
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def read_result(path: str | Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Inverse of write_result. Validates envelope keys exist; returns (envelope, payload)."""
    with open(path, encoding="utf-8") as fh:
        doc = json.load(fh)
    envelope, payload = doc["envelope"], doc["payload"]
    missing = [k for k in ENVELOPE_KEYS if k not in envelope]
    if missing:
        raise ValueError(f"{path}: envelope lacks {missing}")
    return envelope, payload


def assert_headline_allowed(envelope: dict[str, Any]) -> None:
    """Raise SyntheticDataError unless envelope["data_source"] == "physionet".

    The report generator and demo exporter call this before printing/exporting any number presented as a
    result. There is no override flag for the report. (The demo exporter has ``--allow-synthetic`` for UI
    development only; it then sets ``synthetic_watermark: true`` and the web page shows a full-width banner.)
    """
    if envelope.get("data_source") != "physionet":
        raise SyntheticDataError(
            f"data_source={envelope.get('data_source')!r}: headline numbers are only allowed from "
            "checksum-verified PhysioNet data")


def _json_default(obj: Any) -> Any:
    """Let numpy scalars/arrays serialise; NaN floats are still rejected by allow_nan=False."""
    import numpy as np

    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"not JSON serialisable: {type(obj).__name__}")


def nan_to_none(obj: Any) -> Any:
    """Recursively replace NaN/Infinity floats by None (JSON null) in dicts/lists/numpy values."""
    import numpy as np

    if isinstance(obj, dict):
        return {k: nan_to_none(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [nan_to_none(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return nan_to_none(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return None if not math.isfinite(f) else f
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj
