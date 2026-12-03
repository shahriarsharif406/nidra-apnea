"""AHI reference, minute labels from events, severity bins, Bland-Altman."""
import numpy as np
import pytest


def _ev(onset, dur, kind="apnea_obstructive"):
    from nidra.data.types import RespEvent

    return RespEvent(onset, dur, kind, kind.upper())


def test_severity_bins_left_closed():
    """4.99->normal, 5->mild, 14.99->mild, 15->moderate, 30->severe, nan->-1."""
    from nidra.eval.ahi import severity_class

    out = severity_class(np.array([4.99, 5.0, 14.99, 15.0, 29.99, 30.0, np.nan]))
    assert out.tolist() == [0, 1, 1, 2, 2, 3, -1]
    assert severity_class(15.0) == 2 and isinstance(severity_class(15.0), int)


def test_events_to_minute_labels_overlap():
    """Event 50 s-70 s marks minutes 0 and 1; event exactly at 60.0-61.0 marks minute 1 only; 'other' ignored."""
    from nidra.eval.ahi import events_to_minute_labels

    assert events_to_minute_labels([_ev(50, 20)], 4).tolist() == [1, 1, 0, 0]
    assert events_to_minute_labels([_ev(60.0, 1.0)], 4).tolist() == [0, 1, 0, 0]
    assert events_to_minute_labels([_ev(100, 20, "other")], 4).tolist() == [0, 0, 0, 0]
    assert events_to_minute_labels([_ev(30, 30)], 4).tolist() == [1, 0, 0, 0]       # ends exactly on the boundary
    assert events_to_minute_labels([_ev(230, 40)], 4).tolist() == [0, 0, 0, 1]      # clipped to the record


def test_reference_ahi_uses_tst():
    """10 counted events, 240 sleep epochs (2 h) + 120 wake epochs -> AHI 5.0; sleep_only variant drops
    events starting in wake."""
    from nidra.eval.ahi import reference_ahi

    stages = np.array([0] * 120 + [2] * 240, dtype=np.int8)             # wake first hour, then 2 h sleep
    events = [_ev(3600 + 60 * i, 20) for i in range(8)] + [_ev(100, 15), _ev(200, 15)] + [_ev(4000, 30, "other")]
    ref = reference_ahi(events, stages)
    assert ref["n_events"] == 10 and ref["tst_h"] == pytest.approx(2.0) and ref["ahi"] == pytest.approx(5.0)
    sleep_only = reference_ahi(events, stages, sleep_only_events=True)
    assert sleep_only["n_events"] == 8 and sleep_only["ahi"] == pytest.approx(4.0)
    assert np.isnan(reference_ahi(events, np.zeros(10, dtype=np.int8))["ahi"])
    assert reference_ahi(events, np.array([-1, 2, 2], dtype=np.int8))["n_epochs_unknown"] == 1


def test_estimate_ami_excludes_abstained():
    """60 minutes, 6 predicted apnea, 30 abstained (including 3 of the apnea) -> ami = 3 / 0.5 h = 6."""
    from nidra.eval.ahi import estimate_ami

    p = np.zeros(60)
    p[:6] = 0.9
    abstain = np.zeros(60, bool)
    abstain[3:33] = True                      # minutes 3..5 are predicted-apnea but abstained
    out = estimate_ami(p, 0.5, abstain)
    assert out["ami"] == pytest.approx(6.0) and out["n_pred_apnea_min"] == 3 and out["coverage"] == 0.5
    assert np.isnan(estimate_ami(p, 0.5, np.ones(60, bool))["ami"])


def test_reference_ami():
    from nidra.eval.ahi import reference_ami

    assert reference_ami(np.array([1, 1, 0, 0, -1, -1])) == pytest.approx(2 / (4 / 60))


def test_bland_altman_and_severity_agreement():
    """Known est/ref vectors -> bias, LoA hand-computed; confusion 4x4 sums to n; at15 counts correct."""
    from nidra.eval.ahi import bland_altman, severity_agreement

    ref = np.array([2.0, 8.0, 12.0, 20.0, 35.0, 50.0])
    est = np.array([4.0, 6.0, 18.0, 14.0, 33.0, 45.0])
    diff = est - ref                                            # [2, -2, 6, -6, -2, -5]
    ba = bland_altman(est, ref)
    assert ba["bias"] == pytest.approx(diff.mean()) and ba["n"] == 6
    assert ba["sd"] == pytest.approx(diff.std(ddof=1))
    assert ba["loa_hi"] - ba["bias"] == pytest.approx(1.96 * ba["sd"])
    assert {"prop_bias_slope", "prop_bias_p"} <= set(ba)
    sev = severity_agreement(est, ref)
    conf = np.array(sev["confusion"])
    assert conf.shape == (4, 4) and conf.sum() == 6
    # ref classes: [0,1,2,3? ...] 2->0, 8->1, 12->1, 20->2, 35->3, 50->3 ; est: 4->0, 6->1, 18->2, 14->1, 33->3, 45->3
    assert conf.tolist() == [[1, 0, 0, 0], [0, 1, 1, 0], [0, 1, 0, 0], [0, 0, 0, 2]]
    assert sev["at15"]["tp"] == 2 and sev["at15"]["fn"] == 1 and sev["at15"]["fp"] == 1 and sev["at15"]["tn"] == 2
    assert sev["at15"]["sensitivity"] == pytest.approx(2 / 3) and sev["at15"]["specificity"] == pytest.approx(2 / 3)
    assert sev["exact_agreement"] == pytest.approx(4 / 6)
    assert -1 <= sev["kappa_linear"] <= 1
    assert np.isnan(bland_altman(np.array([1.0]), np.array([2.0]))["bias"])


def test_fit_ami_to_ahi_identity_fallback():
    """< 5 pairs -> (1.0, 0.0)."""
    from nidra.eval.ahi import fit_ami_to_ahi

    assert fit_ami_to_ahi(np.array([1, 2, 3.0]), np.array([2, 4, 6.0])) == (1.0, 0.0)
    a, b = fit_ami_to_ahi(np.arange(10.0), 2 * np.arange(10.0) + 3)
    assert a == pytest.approx(2.0) and b == pytest.approx(3.0)
    assert fit_ami_to_ahi(np.array([1, 2, 3, 4, np.nan, 6.0]), np.array([1, 2, 3, 4, 5, np.nan])) == (1.0, 0.0)


def test_find_failures_codes_direction_and_order(tmp_path):
    """F1 crossing the 15 boundary (false reassurance sorted first), F2 big error, F3 insufficient, F4 low acc."""
    import pandas as pd

    from nidra.eval.failures import find_failures, merge_failure_notes

    cfg = {"ahi": {"severity_edges": [5, 15, 30]}}
    nan = float("nan")
    rows = [
        ("ucddb002", "ucddb", "E1", 10.0, 20.0, 0.9, "ok", nan),      # false alarm (F1)
        ("ucddb003", "ucddb", "E1", 40.0, 10.0, 0.9, "ok", nan),      # false reassurance + F2
        ("ucddb004", "ucddb", "E1", 60.0, 20.0, 0.9, "ok", nan),      # F2 only (both >= 15)
        ("ucddb005", "ucddb", "E1", 20.0, nan, 0.4, "insufficient_signal", nan),  # F3, no estimate
        ("a05", "apnea-ecg", "H1", nan, nan, 1.0, "ok", 0.55),        # F4
        ("a06", "apnea-ecg", "H1", nan, nan, 1.0, "ok", 0.90),        # fine
        ("ucddb006", "ucddb", "E1", 20.0, 22.0, 0.9, "ok", nan),      # fine
    ]
    df = pd.DataFrame(rows, columns=["record_id", "dataset", "protocol", "ahi_ref", "ahi_hat", "coverage",
                                     "status", "minute_accuracy"])
    cases = find_failures(df, cfg)
    by = {c["record_id"]: c for c in cases}
    assert set(by) == {"ucddb002", "ucddb003", "ucddb004", "ucddb005", "a05"}
    assert by["ucddb002"]["codes"] == ["F1"] and by["ucddb002"]["direction"] == "false_alarm"
    assert by["ucddb003"]["codes"] == ["F1", "F2"] and by["ucddb003"]["direction"] == "false_reassurance"
    assert by["ucddb004"]["codes"] == ["F2"] and by["ucddb004"]["direction"] is None
    assert by["ucddb005"]["codes"] == ["F3"] and by["ucddb005"]["ahi_hat"] is None
    assert by["a05"]["codes"] == ["F4"]
    assert cases[0]["record_id"] == "ucddb003" and cases[1]["record_id"] == "ucddb002"
    assert all(c["explanation"] == "" for c in cases)
    notes = tmp_path / "failure_notes.yaml"
    notes.write_text("ucddb003: central apnea dominant, little heart-rate cycling\n")
    assert merge_failure_notes(cases, notes)[0]["explanation"].startswith("central apnea")
