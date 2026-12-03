"""Metric correctness against hand-computed values; bootstrap behaviour."""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score


def test_minute_metrics_hand_example():
    """y=[1,1,0,0], p=[.9,.4,.6,.1], thr=.5 -> sens .5, spec .5, acc .5; auroc .75 (matches sklearn)."""
    from nidra.eval.metrics import minute_metrics

    y, p = np.array([1, 1, 0, 0]), np.array([0.9, 0.4, 0.6, 0.1])
    m = minute_metrics(y, p, 0.5)
    assert (m["sensitivity"], m["specificity"], m["accuracy"]) == (0.5, 0.5, 0.5)
    assert m["auroc"] == pytest.approx(0.75) == pytest.approx(roc_auc_score(y, p))
    assert m["ppv"] == 0.5 and m["npv"] == 0.5 and m["n"] == 4 and m["coverage"] == 1.0
    assert m["brier"] == pytest.approx(np.mean((p - y) ** 2))
    assert np.isnan(minute_metrics(np.array([0, 0]), np.array([0.1, 0.2]), 0.5)["auroc"])
    assert minute_metrics(np.array([1, -1, 0]), np.array([0.9, 0.9, 0.1]), 0.5)["n"] == 2  # y == -1 dropped


def test_abstain_policies():
    """'exclude' drops abstained rows; 'as_negative' counts them as predicted 0 (sensitivity can only drop)."""
    from nidra.eval.metrics import minute_metrics

    y = np.array([1, 1, 1, 0, 0, 0])
    p = np.array([0.9, 0.8, 0.7, 0.1, 0.2, 0.3])
    ab = np.array([False, True, False, False, False, True])
    ex = minute_metrics(y, p, 0.5, ab, "exclude")
    neg = minute_metrics(y, p, 0.5, ab, "as_negative")
    assert ex["n"] == 4 and ex["sensitivity"] == 1.0 and ex["coverage"] == pytest.approx(4 / 6)
    assert neg["n"] == 6 and neg["sensitivity"] == pytest.approx(2 / 3)
    assert neg["sensitivity"] <= ex["sensitivity"]
    with pytest.raises(ValueError):
        minute_metrics(y, p, 0.5, ab, "drop")


def test_ece_perfect_and_bad():
    """p == empirical frequency per bin -> ECE ~ 0; p=0.9 for all with 50% positives -> ECE 0.4."""
    from nidra.eval.metrics import ece, reliability_bins

    y = np.array([1, 0] * 50)
    assert ece(y, np.full(100, 0.5)) == pytest.approx(0.0)
    assert ece(y, np.full(100, 0.9)) == pytest.approx(0.4)
    rb = reliability_bins(y, np.full(100, 0.9))
    assert rb["count"][9] == 100 and rb["mean_pred"][0] is None and rb["frac_pos"][9] == 0.5


def test_youden_threshold_simple():
    """Perfectly separable scores -> threshold between classes."""
    from nidra.eval.metrics import youden_threshold

    thr = youden_threshold(np.array([0, 0, 0, 1, 1, 1]), np.array([0.1, 0.2, 0.3, 0.6, 0.7, 0.9]))
    assert 0.3 < thr <= 0.6
    assert youden_threshold(np.zeros(5), np.linspace(0, 1, 5)) == 0.5          # one class only


def test_weighted_kappa_and_risk_coverage():
    from nidra.eval.metrics import risk_coverage, weighted_kappa

    a = np.array([0, 1, 2, 3, 3])
    assert weighted_kappa(a, a) == pytest.approx(1.0)
    assert weighted_kappa(a, np.array([3, 2, 1, 0, 0])) < 0
    rc = risk_coverage(np.array([1, 0, 1, 0]), np.array([0.9, 0.1, 0.2, 0.2]), 0.5, np.array([0.9, 0.9, 0.2, 0.2]))
    i = rc["sqi_cut"].index(0.5) if 0.5 in rc["sqi_cut"] else 10
    assert rc["coverage"][0] == 1.0 and rc["error"][0] == pytest.approx(0.25) and rc["error"][i] == 0.0


def test_cluster_bootstrap_resamples_clusters_not_rows():
    """Two clusters of very different sizes: replicate row counts vary in steps of cluster sizes; seed ->
    identical CI; CI of mean of N(0,1) clusters covers 0."""
    from nidra.eval.bootstrap import cluster_bootstrap

    df = pd.DataFrame({"c": ["big"] * 100 + ["small"] * 3, "x": 1.0})
    sizes = set()

    def stat(d):
        sizes.add(len(d))
        return float(len(d))

    cluster_bootstrap(df, "c", stat, B=200, seed=1)
    assert sizes <= {6, 103, 200, 206}  # (small,small) (big,small) (big,big) combos: 6, 103, 200  (+point 103)
    assert len(sizes) >= 3

    rng = np.random.default_rng(0)
    clusters = pd.DataFrame({"c": np.repeat(np.arange(40), 5), "x": rng.normal(0, 1, 200)})
    r1 = cluster_bootstrap(clusters, "c", lambda d: d.x.mean(), B=300, seed=7)
    r2 = cluster_bootstrap(clusters, "c", lambda d: d.x.mean(), B=300, seed=7)
    assert r1 == r2 and r1["lo"] <= 0 <= r1["hi"] and r1["n_clusters"] == 40 and r1["method"] == "cluster-percentile"
    assert r1["lo"] < r1["point"] < r1["hi"]


def test_paired_gap_zero_for_identical_inputs():
    """Same frame twice -> gap point 0, lo == hi == 0."""
    from nidra.eval.bootstrap import paired_gap_bootstrap

    rng = np.random.default_rng(1)
    df = pd.DataFrame({"c": np.repeat(np.arange(10), 4), "x": rng.normal(size=40)})
    gap = paired_gap_bootstrap(df, df.copy(), "c", lambda d: d.x.mean(), B=100, seed=3)
    assert gap["point"] == 0 and gap["lo"] == 0 and gap["hi"] == 0
    shifted = paired_gap_bootstrap(df.assign(x=df.x + 1), df, "c", lambda d: d.x.mean(), B=100, seed=3)
    assert shifted["point"] == pytest.approx(1.0) and shifted["lo"] == pytest.approx(1.0)


def test_paired_gap_uses_only_shared_clusters():
    from nidra.eval.bootstrap import paired_gap_bootstrap

    a = pd.DataFrame({"c": [1, 1, 2, 3], "x": [1.0] * 4})
    b = pd.DataFrame({"c": [2, 3, 4], "x": [1.0] * 3})
    assert paired_gap_bootstrap(a, b, "c", lambda d: d.x.mean(), B=20, seed=0)["n_clusters"] == 2


def test_record_bootstrap_and_multi():
    from nidra.eval.bootstrap import cluster_bootstrap_multi, record_bootstrap

    est, ref = np.arange(20.0) + 2.0, np.arange(20.0)
    r = record_bootstrap({"est": est, "ref": ref}, lambda est, ref: float(np.mean(np.abs(est - ref))), B=100, seed=0)
    assert r["point"] == 2.0 and r["lo"] == r["hi"] == 2.0 and r["n_clusters"] == 20
    df = pd.DataFrame({"c": np.repeat(np.arange(8), 3), "x": np.arange(24.0)})
    out = cluster_bootstrap_multi(df, "c", lambda d: {"mean": d.x.mean(), "max": d.x.max()}, B=50, seed=0)
    assert set(out) == {"mean", "max"} and out["max"]["point"] == 23.0
