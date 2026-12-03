"""Config hashing and provenance envelope + synthetic guard."""
import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from conftest import ROOT


def test_config_hash_ignores_key_order_and_meta():
    """Same dict with shuffled keys and a different _meta -> identical hash; changing one leaf value -> different."""
    from nidra.config import config_hash

    a = {"seed": 1, "eval": {"B": 10, "alpha": 0.05}, "_meta": {"config_path": "x"}}
    b = {"_meta": {"config_path": "other"}, "eval": {"alpha": 0.05, "B": 10}, "seed": 1}
    assert config_hash(a) == config_hash(b)
    b["eval"]["B"] = 11
    assert config_hash(a) != config_hash(b)


def test_override_parsing_and_typo_protection():
    """--set eval.bootstrap_B=200 sets an int; --set evl.x=1 raises KeyError; data.source=foo raises ValueError."""
    from nidra.config import load_config

    path = ROOT / "configs" / "smoke.yaml"
    cfg = load_config(path, ["eval.bootstrap_B=200", "eval.protocols=[L1,H1]"])
    assert cfg["eval"]["bootstrap_B"] == 200 and isinstance(cfg["eval"]["bootstrap_B"], int)
    assert cfg["eval"]["protocols"] == ["L1", "H1"]
    with pytest.raises(KeyError):
        load_config(path, ["evl.x=1"])
    with pytest.raises(ValueError):
        load_config(path, ["data.source=foo"])


def _schema_validator() -> Draft202012Validator:
    from referencing import Registry, Resource

    registry = Registry()
    for f in (ROOT / "docs" / "schemas").glob("*.json"):
        doc = json.loads(f.read_text())
        registry = registry.with_resource(doc["$id"], Resource.from_contents(doc))
    schema = json.loads((ROOT / "docs" / "schemas" / "envelope.schema.json").read_text())
    return Draft202012Validator(schema, registry=registry)


def test_envelope_has_all_required_fields_and_validates_schema(smoke_cfg):
    """make_envelope output validates against docs/schemas/envelope.schema.json."""
    from nidra.provenance import ENVELOPE_KEYS, make_envelope

    env = make_envelope(smoke_cfg, ["apnea-ecg", "ucddb"], "synthetic", protocol="H1")
    assert set(ENVELOPE_KEYS) <= set(env)
    _schema_validator().validate(env)


def test_assert_headline_allowed_refuses_synthetic(smoke_cfg):
    """synthetic -> SyntheticDataError; physionet -> no error; any other string -> ValueError at make_envelope."""
    from nidra.provenance import SyntheticDataError, assert_headline_allowed, make_envelope

    with pytest.raises(SyntheticDataError):
        assert_headline_allowed(make_envelope(smoke_cfg, "ucddb", "synthetic"))
    assert_headline_allowed(make_envelope(smoke_cfg, "ucddb", "physionet"))
    with pytest.raises(ValueError):
        make_envelope(smoke_cfg, "ucddb", "real")  # type: ignore[arg-type]


def test_write_result_rejects_nan(tmp_path, smoke_cfg):
    """payload containing float('nan') -> ValueError (no silent NaN in JSON)."""
    from nidra.provenance import make_envelope, read_result, write_result

    env = make_envelope(smoke_cfg, "ucddb", "synthetic")
    with pytest.raises(ValueError):
        write_result(tmp_path / "a.json", {"x": float("nan")}, env)
    out = write_result(tmp_path / "b.json", {"x": 1.5}, env)
    env2, payload = read_result(out)
    assert payload == {"x": 1.5} and env2["config_hash"] == env["config_hash"]
