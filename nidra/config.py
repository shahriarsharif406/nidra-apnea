"""Config loading and hashing.

The config is a plain nested dict loaded from YAML. The SHA-256 of its canonical JSON form is the
`config_hash` written into every result envelope, so two runs with the same hash used the same settings.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict[str, Any]:
    """Load a YAML config and apply dotted CLI overrides.

    Args:
        path: YAML file (e.g. ``configs/default.yaml``).
        overrides: strings like ``"eval.bootstrap_B=200"``; value parsed with ``yaml.safe_load`` so
            numbers/bools/lists work. Unknown top-level keys raise ``KeyError`` (typo protection).

    Returns:
        Resolved config dict. Adds ``cfg["_meta"]["config_path"]`` (str) — excluded from the hash.

    Raises:
        KeyError: override targets a key path whose first segment is not in the file.
        ValueError: ``data.source`` not in {"physionet", "synthetic"}.
    """
    import yaml

    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"override must look like key.sub=value, got {item!r}")
        dotted, raw = item.split("=", 1)
        keys = dotted.split(".")
        if keys[0] not in cfg:
            raise KeyError(f"unknown top-level config key {keys[0]!r} in override {item!r}")
        node = cfg
        for k in keys[:-1]:
            node = node.setdefault(k, {})
        node[keys[-1]] = yaml.safe_load(raw)
    if cfg["data"]["source"] not in ("physionet", "synthetic"):
        raise ValueError(f"data.source must be 'physionet' or 'synthetic', got {cfg['data']['source']!r}")
    cfg["_meta"] = {"config_path": str(path)}
    return cfg


def config_hash(cfg: dict[str, Any]) -> str:
    """SHA-256 hex digest of ``json.dumps(cfg_without__meta, sort_keys=True, separators=(",", ":"))``.

    Must be invariant to key order and to the ``_meta`` key. Floats serialised by json default repr.
    """
    body = {k: v for k, v in cfg.items() if k != "_meta"}
    canon = json.dumps(body, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()
