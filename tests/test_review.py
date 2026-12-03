"""Independent reviewer tests (REVIEW.md): hand-computed metric cases, label-leak probes, provenance guard.
All data synthetic or hand-made."""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from conftest import write_test_stamp


# ----------------------------------------------------------------------------- provenance / synthetic guard
def _files(root):
    root.mkdir(parents=True, exist_ok=True)
    (root / "RECORDS").write_text("a01\n")
    (root / "a01.hea").write_text("a01 1 100 6000\n")
    (root / "a01.dat").write_bytes(b"\x00\x01" * 100)


def test_forged_stamp_is_not_verified(tmp_path):
    from nidra.data.registry import is_verified

    _files(tmp_path)
    (tmp_path / ".nidra_verified.json").write_text('{"ok": true}')
    assert not is_verified(tmp_path)                       # no SHA256SUMS.txt
    (tmp_path / "SHA256SUMS.txt").write_text("0" * 64 + "  a01.dat\n")
    assert not is_verified(tmp_path)                       # stamp lacks / mismatches the sums hash


def test_genuine_style_stamp_verified_and_tamper_detected(tmp_path):
    from nidra.data.registry import is_verified

    _files(tmp_path)
    write_test_stamp(tmp_path)
    assert is_verified(tmp_path)
    (tmp_path / "a01.dat").write_bytes(b"\x07\x07" * 100)  # file changed after verification
    (tmp_path / "SHA256SUMS.txt").touch()                  # new mtime -> cache key changes
    import os, time
    os.utime(tmp_path / ".nidra_verified.json", ns=(time.time_ns(), time.time_ns() + 1))
    assert not is_verified(tmp_path)


def test_unlisted_data_file_fails_verification(tmp_path):
    from nidra.data.registry import is_verified

    _files(tmp_path)
    write_test_stamp(tmp_path)
    (tmp_path / "x99.dat").write_bytes(b"\x00")            # smuggled-in record, not in SHA256SUMS
    os_t = (tmp_path / ".nidra_verified.json")
    import os, time
    os.utime(os_t, ns=(time.time_ns(), time.time_ns() + 7))
    assert not is_verified(tmp_path)


def test_synthetic_folder_with_forged_stamp_cannot_load_as_physionet(tmp_path, smoke_cfg):
    from nidra.data.registry import DataNotAvailableError, iter_recordings

    smoke_cfg["data"]["apnea_ecg_root"] = str(tmp_path / "ae")
    next(iter_recordings("apnea-ecg", smoke_cfg, limit=1))     # writes synthetic files
    (tmp_path / "ae" / ".nidra_verified.json").write_text('{"ok": true}')
    smoke_cfg["data"]["source"] = "physionet"
    with pytest.raises(DataNotAvailableError):
        next(iter_recordings("apnea-ecg", smoke_cfg))


# ----------------------------------------------------------------------------- AHI / agreement, by hand
def _ev(onset, dur, kind="apnea_obstructive"):
    from nidra.data.types import RespEvent
    return RespEvent(float(onset), float(dur), kind, kind)


def test_reference_ahi_hand_case():
    """240 epochs (2 h); first 60 epochs Wake (30 min), rest N2 -> TST = 1.5 h. 4 apnea/hypopnea events
    (one starts in Wake) + 1 'other' (PB) -> AHI = 4 / 1.5 = 2.6667; sleep-only = 3 / 1.5 = 2.0."""
    from nidra.eval.ahi import reference_ahi

    stages = np.array([0] * 60 + [2] * 180, dtype=np.int8)
    evs = [_ev(100, 15), _ev(2000, 20), _ev(3000, 12, "hypopnea_obstructive"), _ev(5000, 30, "apnea_central"),
           _ev(6000, 40, "other")]
    r = reference_ahi(evs, stages)
    assert r["tst_h"] == pytest.approx(1.5)
    assert r["n_events"] == 4 and r["ahi"] == pytest.approx(4 / 1.5)
    s = reference_ahi(evs, stages, sleep_only_events=True)
    assert s["n_events"] == 3 and s["ahi"] == pytest.approx(2.0)


def test_mae_bland_altman_hand_case():
    from nidra.eval.ahi import bland_altman
    from nidra.experiments.external import _mae

    est, ref = np.array([10.0, 20.0, 30.0, 4.0]), np.array([8.0, 22.0, 26.0, 4.0])
    # diffs 2, -2, 4, 0 -> MAE 2.0, bias 1.0, sd = sqrt(((1)^2+(-3)^2+(3)^2+(-1)^2)/3) = sqrt(20/3)
    assert _mae(est, ref) == pytest.approx(2.0)
    ba = bland_altman(est, ref)
    sd = math.sqrt(20 / 3)
    assert ba["bias"] == pytest.approx(1.0) and ba["sd"] == pytest.approx(sd)
    assert ba["loa_lo"] == pytest.approx(1 - 1.96 * sd) and ba["loa_hi"] == pytest.approx(1 + 1.96 * sd)
    assert ba["n"] == 4


def test_severity_edges_and_screening_hand_case():
    from nidra.eval.ahi import severity_agreement, severity_class
    from nidra.experiments.external import _screen

    vals = np.array([0, 4.999, 5, 14.999, 15, 29.999, 30, 80])
    assert severity_class(vals).tolist() == [0, 0, 1, 1, 2, 2, 3, 3]
    ref = np.array([3.0, 10.0, 16.0, 40.0, 20.0, 14.9])
    est = np.array([6.0, 4.0, 12.0, 35.0, 15.0, 15.0])
    # at 15: ref+ = {16,40,20}; est+ = {35,15,15(ref 14.9)} -> tp=2 (40,20), fn=1 (16), fp=1 (14.9), tn=2
    sev = severity_agreement(est, ref)
    assert {k: sev["at15"][k] for k in ("tp", "fn", "fp", "tn")} == {"tp": 2, "fn": 1, "fp": 1, "tn": 2}
    assert _screen(est, ref, "sensitivity") == pytest.approx(2 / 3)
    assert _screen(est, ref, "specificity") == pytest.approx(2 / 3)
    # classes ref [0,1,2,3,2,1] est [1,0,1,3,2,2] -> exact 2/6
    assert sev["exact_agreement"] == pytest.approx(2 / 6)
    conf = np.array(sev["confusion"])
    assert conf.sum() == 6 and conf[0, 1] == 1 and conf[1, 0] == 1 and conf[2, 1] == 1 and conf[1, 2] == 1


def test_linear_weighted_kappa_by_formula():
    from nidra.eval.metrics import weighted_kappa

    a = np.array([0, 1, 2, 3, 2, 1])
    b = np.array([1, 0, 1, 3, 2, 2])
    k = 4
    o = np.zeros((k, k))
    for i, j in zip(a, b):
        o[i, j] += 1
    w = np.abs(np.subtract.outer(np.arange(k), np.arange(k)))  # linear disagreement weights
    e = np.outer(o.sum(1), o.sum(0)) / o.sum()
    expected = 1 - (w * o).sum() / (w * e).sum()
    assert weighted_kappa(a, b) == pytest.approx(expected)


def test_ece_and_minute_metrics_hand_case():
    from nidra.eval.metrics import ece, minute_metrics

    # bin 0: p=.05 x2, y={0,1} -> |.05-.5|=.45; bin 9: p=.95 x2, y={1,1} -> .05 ; ECE=(2*.45+2*.05)/4=.25
    assert ece(np.array([0, 1, 1, 1]), np.array([0.05, 0.05, 0.95, 0.95])) == pytest.approx(0.25)
    assert ece(np.array([1, 1]), np.array([1.0, 1.0])) == pytest.approx(0.0)  # p == 1.0 lands in last bin
    y = np.array([1, 1, 1, 0, 0, 0, 0, -1])
    p = np.array([.9, .6, .2, .7, .1, .1, .3, .9])
    m = minute_metrics(y, p, 0.5)
    # tp=2 fn=1 fp=1 tn=3; the -1 row is dropped
    assert m["n"] == 7 and m["sensitivity"] == pytest.approx(2 / 3) and m["specificity"] == pytest.approx(3 / 4)
    assert m["accuracy"] == pytest.approx(5 / 7)


def test_ami_hand_case():
    from nidra.eval.ahi import estimate_ami, reference_ami

    lab = np.array([1] * 15 + [0] * 45 + [-1] * 10)          # 15 apnea min in 60 labelled -> 15/h
    assert reference_ami(lab) == pytest.approx(15.0)
    p = np.array([0.9] * 30 + [0.1] * 90)                    # 120 min, 30 above threshold
    ab = np.zeros(120, bool)
    ab[:10] = True                                           # 10 abstained (all predicted apnea)
    e = estimate_ami(p, 0.5, ab)
    assert e["analysable_h"] == pytest.approx(110 / 60) and e["ami"] == pytest.approx(20 / (110 / 60))


# ----------------------------------------------------------------------------- label-leak probes
def _toy_table(seed=0, n_rec=12, n_min=80):
    from nidra.features.build import FEATURE_NAMES

    rng = np.random.default_rng(seed)
    rows = []
    for r in range(n_rec):
        lab = (rng.random(n_min) < rng.uniform(0.1, 0.6)).astype(np.int8)
        X = rng.normal(size=(n_min, len(FEATURE_NAMES))) + lab[:, None] * 0.8
        d = pd.DataFrame(X, columns=FEATURE_NAMES)
        d["record_id"], d["minute"], d["label"] = f"r{r:02d}", np.arange(n_min), lab
        d["abstain"], d["sqi"], d["group"] = rng.random(n_min) < 0.05, 1.0, f"g{r // 2:02d}"
        d["data_source"] = "synthetic"
        rows.append(d)
    return pd.concat(rows, ignore_index=True)


@pytest.mark.parametrize("protocol", ["H1", "L2"])
def test_test_fold_labels_cannot_change_predictions_or_thresholds(smoke_cfg, protocol):
    """Scramble the labels of every test row: predictions and per-fold thresholds of test rows must not move.
    (Fails if a label, calibrator or threshold of a test row leaks into training/calibration.)"""
    from nidra.eval.splits import split_H1_grouped
    from nidra.experiments.common import run_cv

    df = _toy_table()
    if protocol == "H1":
        splits = split_H1_grouped(df, "group", 3, 1)
    else:
        test = np.flatnonzero(df["record_id"].isin(["r10", "r11"]).to_numpy())
        splits = [(np.setdiff1d(np.arange(len(df)), test), test)]
    base = run_cv(df, splits, "M2", smoke_cfg, 1, "group", protocol)
    for k, (_, te) in enumerate(splits):
        df2 = df.copy()
        df2.loc[df2.index[te], "label"] = 1 - df2["label"].to_numpy()[te]
        out = run_cv(df2, [splits[k]], "M2", smoke_cfg, 1, "group", protocol)
        ref = base[base["fold"] == k].reset_index(drop=True)
        np.testing.assert_array_equal(out["p"].to_numpy(), ref["p"].to_numpy())
        np.testing.assert_array_equal(out["threshold"].to_numpy(), ref["threshold"].to_numpy())


def test_external_outputs_ignore_ucddb_labels_and_refs(smoke_cfg, tmp_path):
    """E1: the model, threshold and AHI estimates must not depend on UCDDB labels or reference AHI."""
    from nidra.experiments.external import run_external

    smoke_cfg["eval"]["bootstrap_B"] = 20
    smoke_cfg["ahi"]["min_record_hours"] = 0.5
    ae = _toy_table(1)
    uc = _toy_table(2, n_rec=5, n_min=90).drop(columns=["group"])
    uc["record_id"] = uc["record_id"].str.replace("r", "ucddb0")
    refs = {r: {"ahi": float(i * 7), "ahi_sleep_only": float(i * 6), "tst_h": 1.4, "n_events": float(i * 10)}
            for i, r in enumerate(sorted(uc["record_id"].unique()))}
    a = run_external(ae, uc, refs, pd.DataFrame(), smoke_cfg, tmp_path / "a")
    uc2 = uc.copy()
    uc2["label"] = 1 - uc2["label"]
    refs2 = {r: {**v, "ahi": 99.0 - v["ahi"]} for r, v in refs.items()}
    b = run_external(ae, uc2, refs2, pd.DataFrame(), smoke_cfg, tmp_path / "b")
    assert sum(r["ahi_hat"] is not None for r in a["per_record"]) >= 3   # the probe really scored records
    assert a["threshold"] == b["threshold"]
    assert [r["ahi_hat"] for r in a["per_record"]] == [r["ahi_hat"] for r in b["per_record"]]
    oa = pd.read_csv(tmp_path / "a" / "oof_ucddb_E1.csv.gz")
    ob = pd.read_csv(tmp_path / "b" / "oof_ucddb_E1.csv.gz")
    np.testing.assert_array_equal(oa["p"].to_numpy(), ob["p"].to_numpy())


def test_cluster_bootstrap_replicates_are_whole_clusters():
    """Each replicate's row count must be a sum of whole cluster sizes (sizes 1, 10, 100 here)."""
    from nidra.eval.bootstrap import cluster_bootstrap

    df = pd.DataFrame({"c": ["a"] * 1 + ["b"] * 10 + ["c"] * 100, "v": 1.0})
    seen = []
    cluster_bootstrap(df, "c", lambda d: seen.append(len(d)) or 0.0, B=200, seed=3)
    possible = {i * 1 + j * 10 + k * 100 for i in range(4) for j in range(4) for k in range(4) if i + j + k == 3}
    assert set(seen[1:]) <= possible and len(set(seen[1:])) > 3


def test_u2_flags_column_shift_from_unit_tokens(tmp_path):
    """A header with a unit token ('(min)') shifts values one column; U2 must fail, not report 'held'."""
    from nidra.data.verify import check_u2

    (tmp_path / "additional-information.txt").write_text(
        "Record Length (min) Age Sex Height Weight\n"
        "a01 489 51 M 175 102\n"
        "a02 529 38 M 180 70\n")
    got = check_u2(tmp_path)
    assert got["status"] == "failed" and got["observed"]["values_out_of_plausible_range"]
    (tmp_path / "additional-information.txt").write_text(
        "Record Age Sex Height Weight\na01 51 M 175 102\na02 38 F 160 70\n")
    assert check_u2(tmp_path)["status"] == "held"
