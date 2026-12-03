"""Shared fixtures. All data here is SYNTHETIC (nidra.data.synthetic) — tests never touch PhysioNet unless
marked @pytest.mark.physionet (skipped when data/apnea-ecg/.nidra_verified.json is absent)."""
from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TODO = "TODO(sonnet): implement this test (see TASKS_FOR_SONNET.md)"


@pytest.fixture(scope="session")
def syn_apnea_record():
    """30-min synthetic Apnea-ECG-style record (fs 100, ~30 % apnea minutes, 5 % noisy minutes), seed 1."""
    from nidra.data.synthetic import generate_recording
    try:
        return generate_recording("syn_a01", seed=1, hours=0.5, style="apnea-ecg")
    except NotImplementedError:
        pytest.skip("synthetic generator not implemented yet")


@pytest.fixture(scope="session")
def syn_ucddb_record():
    """60-min synthetic UCDDB-style record (fs 128, events + stages), seed 2."""
    from nidra.data.synthetic import generate_recording
    try:
        return generate_recording("syn_ucddb002", seed=2, hours=1.0, style="ucddb")
    except NotImplementedError:
        pytest.skip("synthetic generator not implemented yet")


@pytest.fixture
def smoke_cfg():
    from nidra.config import load_config
    try:
        return load_config(ROOT / "configs" / "smoke.yaml")
    except NotImplementedError:
        pytest.skip("load_config not implemented yet")


def physionet_available() -> bool:
    return (ROOT / "data" / "apnea-ecg" / ".nidra_verified.json").exists()


def write_test_stamp(root: Path) -> None:
    """TEST ONLY: write SHA256SUMS.txt over the files in ``root`` plus a matching stamp, exactly as
    scripts/download_data.py would after a verified download (so registry.is_verified accepts the folder)."""
    import hashlib
    import json

    root = Path(root)
    lines = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}" for p in sorted(root.iterdir())
             if p.is_file() and p.name not in (".nidra_verified.json", "SHA256SUMS.txt")]
    text = "\n".join(lines) + "\n"
    (root / "SHA256SUMS.txt").write_text(text, encoding="utf-8")
    (root / ".nidra_verified.json").write_text(json.dumps(
        {"ok": True, "dataset": "test", "n_files": len(lines),
         "sha256sums_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}))
