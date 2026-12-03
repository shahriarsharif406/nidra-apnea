"""The JSON schemas themselves and the exporter's validation."""
import json

import pandas as pd
import pytest
from jsonschema import Draft202012Validator

from conftest import ROOT


def test_all_schemas_are_valid_and_resolve_refs():
    """Every docs/schemas/*.json passes Draft202012Validator.check_schema; a registry resolves
    envelope.schema.json and ci.schema.json refs."""
    from nidra.export.demo_json import validator

    files = sorted((ROOT / "docs" / "schemas").glob("*.json"))
    assert len(files) == 8
    for f in files:
        Draft202012Validator.check_schema(json.loads(f.read_text()))
        validator(f.name.removesuffix(".schema.json"))
    # a $ref must really resolve: a CI object with a string point is rejected by the manifest's ci reference
    bad = {"point": "x", "lo": 0, "hi": 1}
    with pytest.raises(Exception):
        validator("ahi_ucddb").validate({"mae": bad})


def _oof(n=5):
    return pd.DataFrame({"minute": range(n), "p": [0.1] * n, "label": [0] * n, "abstain": [False] * n,
                         "sqi": [0.9] * n, "threshold": [0.4] * n})


def _meta(n, stage=None, dataset="apnea-ecg", protocol="H1"):
    return {"record_id": "a01", "dataset": dataset, "protocol": protocol, "held_out_note": "x",
            "hr_bpm": [60.0] * n, "edr": [1.0] * n, "stage": stage, "failure_codes": []}


SUMMARY = {"n_minutes": 5, "coverage": 1.0, "status": "ok", "ami_ref": 0.0, "ami_hat": 0.0, "ahi_ref": None,
           "ahi_hat": None, "severity_ref": None, "severity_hat": None, "minute_accuracy": 1.0,
           "minute_sensitivity": None, "minute_specificity": 1.0}


def test_night_arrays_equal_length_enforced(tmp_path, smoke_cfg):
    """export_night raises ValueError when minutes arrays differ in length (schema can't express this)."""
    from nidra.export.demo_json import export_night
    from nidra.provenance import make_envelope

    env = make_envelope(smoke_cfg, "apnea-ecg", "synthetic")
    with pytest.raises(ValueError, match="differ in length"):
        export_night(_oof(), _meta(4), [], SUMMARY, env, tmp_path)
    assert export_night(_oof(), _meta(5), [], SUMMARY, env, tmp_path).exists()


def test_apnea_ecg_night_has_no_ahi(tmp_path, smoke_cfg):
    """Apnea-ECG night: summary.ahi_ref/ahi_hat/severity_* are null (no event labels => no AHI claim)."""
    from nidra.export.demo_json import export_night
    from nidra.provenance import make_envelope

    env = make_envelope(smoke_cfg, "apnea-ecg", "synthetic")
    path = export_night(_oof(), _meta(5), [], SUMMARY, env, tmp_path)
    doc = json.loads(path.read_text())
    assert doc["minutes"]["stage"] is None
    assert all(doc["summary"][k] is None for k in ("ahi_ref", "ahi_hat", "severity_ref", "severity_hat"))
    assert path.parent.name == "nights"
