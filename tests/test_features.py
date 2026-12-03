"""Feature table shape, label-blindness and the CVHR signal."""
import ast
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from conftest import ROOT


@pytest.fixture(scope="module")
def table(syn_apnea_record):
    from nidra.config import load_config
    from nidra.features.build import build_feature_table

    cfg = load_config(ROOT / "configs" / "smoke.yaml")
    return build_feature_table(syn_apnea_record, cfg)


def test_feature_table_columns_and_rows(syn_apnea_record, table):
    """columns == ID_COLUMNS + FEATURE_NAMES; one row per minute; minute index 0..n-1."""
    from nidra.features.build import FEATURE_NAMES, ID_COLUMNS

    df, meta = table
    assert list(df.columns) == ID_COLUMNS + FEATURE_NAMES and len(FEATURE_NAMES) == 23
    assert len(df) == syn_apnea_record.n_minutes
    assert df["minute"].tolist() == list(range(len(df)))
    assert meta["rpeak_method"] in ("neurokit", "scipy") and len(meta["template"]) == 51
    assert (df["data_source"] == "synthetic").all()


def test_features_do_not_depend_on_labels(syn_apnea_record, smoke_cfg, table):
    """Shuffling minute_labels leaves every FEATURE_NAMES column bit-identical (label leakage guard)."""
    from nidra.features.build import FEATURE_NAMES, build_feature_table

    shuffled = np.random.default_rng(0).permutation(syn_apnea_record.minute_labels)
    df2, _ = build_feature_table(replace(syn_apnea_record, minute_labels=shuffled), smoke_cfg)
    df1, _ = table
    pd.testing.assert_frame_equal(df1[FEATURE_NAMES], df2[FEATURE_NAMES], check_exact=True)
    assert not np.array_equal(df1["label"], df2["label"])


def test_signal_and_feature_modules_never_touch_labels():
    """Static guard: nothing in nidra/signal or the per-window feature modules mentions labels/events/stages."""
    banned = {"minute_labels", "events", "stages"}
    files = list((ROOT / "nidra" / "signal").glob("*.py")) + [ROOT / "nidra" / "features" / n
                                                              for n in ("hrv.py", "cvhr.py", "edr.py")]
    for f in files:
        names = {n.attr for n in ast.walk(ast.parse(f.read_text())) if isinstance(n, ast.Attribute)}
        names |= {n.id for n in ast.walk(ast.parse(f.read_text())) if isinstance(n, ast.Name)}
        assert not (banned & names), f"{f.name} references {banned & names}"


def test_cvhr_higher_in_apnea_minutes(table):
    """On synthetic data, median cvhr_vlf_log in apnea minutes > normal minutes (sanity of the feature)."""
    df, _ = table
    ok = ~df["abstain"]
    med = df[ok].groupby("label")["cvhr_vlf_log"].median()
    assert med[1] > med[0]


def test_abstain_minutes_follow_noise(syn_apnea_record, table):
    """Heavy-noise/flat minutes (known only to the generator) are abstained; most clean minutes are not."""
    df, _ = table
    noisy = syn_apnea_record.meta["noisy_minutes"]
    assert df.loc[noisy, "abstain"].all()
    clean = df.drop(index=noisy)
    assert clean["abstain"].mean() < 0.1


def test_per_record_normalisation_label_free(smoke_cfg, table):
    """normalize_per_record output unchanged when labels change; median of each feature ~0 per record."""
    from nidra.features.build import FEATURE_NAMES, normalize_per_record

    df, _ = table
    other = df.copy()
    other["record_id"] = "syn_b"
    both = pd.concat([df, other], ignore_index=True)
    out = normalize_per_record(both, FEATURE_NAMES)
    out2 = normalize_per_record(both.assign(label=1 - both["label"].clip(lower=0)), FEATURE_NAMES)
    pd.testing.assert_frame_equal(out[FEATURE_NAMES], out2[FEATURE_NAMES], check_exact=True)
    kept = out[~out["abstain"]]
    med = kept.groupby("record_id")[FEATURE_NAMES].median()
    assert np.nanmax(np.abs(med.to_numpy())) < 1e-6
    assert np.nanmax(np.abs(df[FEATURE_NAMES].to_numpy())) > 1.0  # raw features were not already ~0


def test_hrv_known_values():
    """Hand-checkable HRV: constant 1.0 s RR -> sdnn 0, rmssd 0, hr 60; alternating 0.9/1.1 -> rmssd 200 ms."""
    from nidra.features.hrv import window_hrv_features

    t = np.arange(1, 61, dtype=float)
    f = window_hrv_features(t, np.ones(60), np.ones(60, bool), 0, 100)
    assert f["sdnn"] == pytest.approx(0) and f["rmssd"] == pytest.approx(0) and f["hr_mean_bpm"] == pytest.approx(60)
    rr = np.tile([0.9, 1.1], 30)
    g = window_hrv_features(np.cumsum(rr), rr, np.ones(60, bool), 0, 1000)
    assert g["rmssd"] == pytest.approx(200.0) and g["pnn50"] == 1.0
    few = window_hrv_features(t[:5], np.ones(5), np.ones(5, bool), 0, 100)
    assert np.isnan(few["sdnn"]) and few["n_valid_rr"] == 5


def test_lomb_band_power_recovers_sine_variance():
    """A 0.1 Hz sine of amplitude 20 sampled irregularly has variance 200; power in 0.04-0.15 Hz ~ that."""
    from nidra.features.hrv import lomb_band_powers

    rng = np.random.default_rng(0)
    t = np.sort(rng.uniform(0, 300, 330))
    x = 20 * np.sin(2 * np.pi * 0.1 * t)
    p = lomb_band_powers(t, x, {"lf": (0.04, 0.15), "hf": (0.15, 0.4)})
    assert 100 < p["lf"] < 400 and p["hf"] < 0.6 * p["lf"]
