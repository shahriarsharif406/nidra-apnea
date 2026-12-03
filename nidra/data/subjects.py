"""Derive subject groups for Apnea-ECG (EVAL_PROTOCOL §4). Conservative: when in doubt, merge."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

# Literature rule [UNVERIFIED U7]: Sensors 2022 (PMC8777653) reports x07 overlapping a05/a10/a20.
LITERATURE_GROUPS: list[set[str]] = [{"x07", "a05", "a10", "a20"}]


class UnionFind:
    """Plain union-find over record ids with ``union(a, b, rule, evidence)`` that also logs why."""

    def __init__(self, items: list[str]) -> None:
        self.parent = {i: i for i in items}
        self.log: list[dict[str, Any]] = []

    def union(self, a: str, b: str, rule: str, evidence: dict[str, Any]) -> None:
        ra, rb = self._find(a), self._find(b)
        self.log.append({"a": a, "b": b, "rule": rule, **evidence})
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)

    def _find(self, x: str) -> str:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]  # path halving
            x = self.parent[x]
        return x

    def groups(self) -> dict[str, str]:
        """record_id -> group id "g00", "g01", ... (numbered by sorted smallest member)."""
        roots: dict[str, list[str]] = {}
        for item in self.parent:
            roots.setdefault(self._find(item), []).append(item)
        ordered = sorted(roots.values(), key=min)
        return {m: f"g{i:02d}" for i, members in enumerate(ordered) for m in members}


def demographic_match(a: pd.Series, b: pd.Series, cfg: dict[str, Any]) -> bool:
    """True if sex equal and |age|, |height|, |weight| within cfg["subjects"] tolerances (1 y, 2 cm, 3 kg).
    Any missing field -> False (this rule cannot fire on missing data)."""
    tol = cfg["subjects"]
    for col in ("age", "sex", "height_cm", "weight_kg"):
        if col not in a or col not in b or pd.isna(a[col]) or pd.isna(b[col]):
            return False
    return bool(a["sex"] == b["sex"] and abs(a["age"] - b["age"]) <= tol["age_tol_y"]
                and abs(a["height_cm"] - b["height_cm"]) <= tol["height_tol_cm"]
                and abs(a["weight_kg"] - b["weight_kg"]) <= tol["weight_tol_kg"])


def demographic_contradiction(a: pd.Series, b: pd.Series) -> bool:
    """True if known sex differs or |age| > 3 y. Missing -> False."""
    sex_a, sex_b = a.get("sex"), b.get("sex")
    if pd.notna(sex_a) and pd.notna(sex_b) and sex_a != sex_b:
        return True
    age_a, age_b = a.get("age"), b.get("age")
    return bool(pd.notna(age_a) and pd.notna(age_b) and abs(age_a - age_b) > 3)


def template_similarity(t1: np.ndarray, t2: np.ndarray) -> float:
    """Pearson r between two z-scored beat templates of equal length, maximised over lags of ±3 samples."""
    a = (np.asarray(t1, dtype=float) - np.mean(t1)) / (np.std(t1) + 1e-12)
    b = (np.asarray(t2, dtype=float) - np.mean(t2)) / (np.std(t2) + 1e-12)
    best = -1.0
    for lag in range(-3, 4):
        x, y = (a[lag:], b[:len(b) - lag]) if lag >= 0 else (a[:lag], b[-lag:])
        if x.std() == 0 or y.std() == 0:
            continue
        best = max(best, float(np.corrcoef(x, y)[0, 1]))
    return best


def derive_subject_groups(record_ids: list[str], info: pd.DataFrame, templates: dict[str, np.ndarray],
                          cfg: dict[str, Any], mode: str = "conservative") -> tuple[dict[str, str], list[dict[str, Any]]]:
    """Return (record_id -> group_id, evidence list).

    mode "conservative": literature rule + demographic rule + template rule (r >= cfg["subjects"]["template_r"]
    and not demographic_contradiction). mode "record": every record its own group (sensitivity analysis).
    Evidence entries: {"a", "b", "rule", "template_r", "demographics": {...}}.
    """
    ids = sorted(record_ids)
    if mode == "record":
        return {r: f"g{i:02d}" for i, r in enumerate(ids)}, []
    if mode != "conservative":
        raise ValueError(f"unknown subject-grouping mode {mode!r}")
    uf = UnionFind(ids)
    demo = lambda r: info.loc[r] if (len(info) and r in info.index) else pd.Series(dtype=object)  # noqa: E731
    for members in LITERATURE_GROUPS:
        present = sorted(members & set(ids))
        for other in present[1:]:
            uf.union(present[0], other, "literature", {"template_r": None, "demographics": {}})
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            da, db = demo(a), demo(b)
            r = template_similarity(templates[a], templates[b]) if a in templates and b in templates else None
            evidence = {"template_r": r, "demographics": _demo_dict(da, db)}
            if demographic_match(da, db, cfg):
                uf.union(a, b, "demographic", evidence)
            elif r is not None and r >= cfg["subjects"]["template_r"] and not demographic_contradiction(da, db):
                uf.union(a, b, "template", evidence)
    return uf.groups(), uf.log


def _demo_dict(a: pd.Series, b: pd.Series) -> dict[str, Any]:
    """Demographics of the two records side by side (only fields present), for the evidence log."""
    out: dict[str, Any] = {}
    for col in ("age", "sex", "height_cm", "weight_kg"):
        if col in a and col in b and pd.notna(a[col]) and pd.notna(b[col]):
            out[col] = [a[col].item() if hasattr(a[col], "item") else a[col],
                        b[col].item() if hasattr(b[col], "item") else b[col]]
    return out
