"""Splits and subject grouping — the core of the honesty claim."""
import numpy as np
import pandas as pd
import pytest

RECORDS = ["a01", "a02", "a03", "b01", "c01", "c02", "x01", "x02", "x03", "x04", "x05", "x06"]
# 12 records in 8 subject groups (x01~a01, x02~a02, x03~a03, x04~b01 are repeat nights)
GROUP_OF = {"a01": "g0", "x01": "g0", "a02": "g1", "x02": "g1", "a03": "g2", "x03": "g2", "b01": "g3",
            "x04": "g3", "c01": "g4", "c02": "g5", "x05": "g6", "x06": "g7"}


@pytest.fixture
def toy():
    rng = np.random.default_rng(0)
    rows = []
    for i, rid in enumerate(RECORDS):
        frac = [0.05, 0.6, 0.3, 0.02, 0.5, 0.15][i % 6]
        for m in range(20):
            rows.append({"record_id": rid, "group": GROUP_OF[rid], "minute": m,
                         "label": int(rng.random() < frac)})
    return pd.DataFrame(rows)


def test_H1_no_group_in_train_and_test(toy):
    """Toy table 12 records / 8 groups: for every fold, set(train groups) & set(test groups) == empty;
    every row tested exactly once."""
    from nidra.eval.splits import split_H1_grouped

    splits = split_H1_grouped(toy, "group", 4, seed=1)
    seen = np.zeros(len(toy), dtype=int)
    for tr, te in splits:
        assert not set(toy.group.iloc[tr]) & set(toy.group.iloc[te])
        seen[te] += 1
    assert (seen == 1).all()


def test_assert_no_group_overlap_catches_leak(toy):
    """Hand-made overlapping split -> AssertionError mentioning the group id."""
    from nidra.eval.splits import assert_no_group_overlap

    idx = np.arange(len(toy))
    leaky = [(idx[: len(idx) // 2 + 5], idx[len(idx) // 2:])]
    with pytest.raises(AssertionError, match="group"):
        assert_no_group_overlap(toy, leaky, "group")
    clean_train = np.flatnonzero((toy.group == "g0").to_numpy())
    clean_test = np.flatnonzero((toy.group != "g0").to_numpy())
    assert_no_group_overlap(toy, [(clean_train, clean_test)], "group")


def test_L1_mixes_records_across_train_and_test(toy):
    """L1 on the toy table: at least one record has minutes in both train and test (it is leaky by design)."""
    from nidra.eval.splits import split_L1_random_minutes

    tr, te = split_L1_random_minutes(toy, 5, seed=1)[0]
    shared = set(toy.record_id.iloc[tr]) & set(toy.record_id.iloc[te])
    assert shared and len(tr) + len(te) == len(toy)


def test_L2_official_split(toy):
    """train ids all start with a/b/c, test ids all start with x."""
    from nidra.eval.splits import split_L2_official

    (tr, te), = split_L2_official(toy)
    assert set(toy.record_id.iloc[tr].str[0]) <= {"a", "b", "c"}
    assert set(toy.record_id.iloc[te].str[0]) == {"x"}
    with pytest.raises(ValueError):
        split_L2_official(toy.assign(label=np.where(toy.record_id.str[0] == "x", -1, toy.label)))


def test_splits_deterministic_given_seed(toy):
    """Same seed -> identical folds; different seed -> different H1 folds."""
    from nidra.eval.splits import inner_group_folds, split_H1_grouped, split_L1_random_minutes

    a, b = split_H1_grouped(toy, "group", 4, 3), split_H1_grouped(toy, "group", 4, 3)
    assert all(np.array_equal(x[1], y[1]) for x, y in zip(a, b))
    folds = [tuple(map(tuple, (tuple(np.unique(toy.group.iloc[te])) for _, te in split_H1_grouped(toy, "group", 4, s))))
             for s in range(6)]
    assert len(set(folds)) > 1
    l1a, l1b = split_L1_random_minutes(toy, 5, 2), split_L1_random_minutes(toy, 5, 2)
    assert np.array_equal(l1a[0][1], l1b[0][1])
    g = toy.group.to_numpy()
    i1, i2 = inner_group_folds(g, 3, 5), inner_group_folds(g, 3, 5)
    assert all(np.array_equal(x[1], y[1]) for x, y in zip(i1, i2))
    for tr, te in i1:
        assert not set(g[tr]) & set(g[te])
    with pytest.raises(ValueError):
        inner_group_folds(np.array(["g"] * 5), 3, 0)


def _info():
    return pd.DataFrame({"age": [50, 50, 60, 61, 40], "sex": ["M", "M", "M", "F", "M"],
                         "height_cm": [175, 175, 170, 170, 180], "weight_kg": [80, 80, 90, 90, 70]},
                        index=pd.Index(["a01", "a02", "a03", "a04", "a05"], name="record_id"))


def test_subject_groups_literature_rule_and_conservative_merge():
    """x07,a05,a10,a20 share a group; two records with equal demographics merge; sex mismatch blocks a
    template-only merge; mode='record' gives one group per record."""
    from nidra.data.subjects import derive_subject_groups

    cfg = {"subjects": {"age_tol_y": 1, "height_tol_cm": 2, "weight_tol_kg": 3, "template_r": 0.97}}
    rng = np.random.default_rng(0)
    base = np.sin(np.linspace(0, 6, 51)) * np.exp(-np.linspace(0, 2, 51))
    templates = {"a01": base, "a02": base + rng.normal(0, 0.001, 51), "a03": rng.normal(0, 1, 51),
                 "a04": rng.normal(0, 1, 51), "a05": rng.normal(0, 1, 51)}
    ids = ["a01", "a02", "a03", "a04", "a05", "a10", "a20", "x07", "b01"]
    groups, evidence = derive_subject_groups(ids, _info(), {**templates, "a10": base[::-1], "a20": -base}, cfg)
    assert groups["x07"] == groups["a05"] == groups["a10"] == groups["a20"]
    assert groups["a01"] == groups["a02"]                         # equal demographics (and similar ECG)
    assert groups["a03"] != groups["a04"]                         # similar age/height but different sex
    assert groups["b01"] not in {groups["a01"], groups["a03"]}
    rules = {e["rule"] for e in evidence}
    assert {"literature", "demographic"} <= rules and all({"a", "b", "template_r", "demographics"} <= set(e) for e in evidence)

    # sex mismatch blocks a template-only merge: identical ECG templates but contradictory demographics
    same = {k: base for k in ["a03", "a04"]}
    g2, ev2 = derive_subject_groups(["a03", "a04"], _info(), same, cfg)
    assert g2["a03"] != g2["a04"] and not ev2
    # ... while the same templates without demographics do merge (template rule)
    g3, ev3 = derive_subject_groups(["a03", "a04"], pd.DataFrame(), same, cfg)
    assert g3["a03"] == g3["a04"] and ev3[0]["rule"] == "template"

    rec, none = derive_subject_groups(ids, _info(), templates, cfg, mode="record")
    assert len(set(rec.values())) == len(ids) and none == []


def test_template_similarity_lag_tolerant():
    from nidra.data.subjects import template_similarity

    x = np.sin(np.linspace(0, 12, 51))
    assert template_similarity(x, x) == pytest.approx(1.0)
    assert template_similarity(x, np.roll(x, 2)) > 0.95
    assert template_similarity(x, -x) < 0
