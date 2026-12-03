"""Preprocessing, R-peaks and SQI on synthetic signals with known ground truth."""
import time

import numpy as np
import pytest


def _clean_minutes_mask(rec, n_samples):
    """Boolean per sample: True outside the synthetic 'noisy' minutes (ground truth kept in meta for tests only)."""
    mask = np.ones(n_samples, dtype=bool)
    spm = int(round(60 * rec.fs))
    for m in rec.meta["noisy_minutes"]:
        mask[m * spm:(m + 1) * spm] = False
    return mask


def test_resample_128_to_100_length_and_tone():
    """10 Hz sine at 128 Hz, 600 s -> 60000 samples at 100 Hz; dominant FFT bin at 10 Hz."""
    from nidra.signal.preprocess import resample_to

    t = np.arange(600 * 128) / 128
    y = resample_to(np.sin(2 * np.pi * 10 * t), 128.0, 100.0)
    assert len(y) == 60000
    spec = np.abs(np.fft.rfft(y))
    assert np.fft.rfftfreq(len(y), 1 / 100)[spec.argmax()] == pytest.approx(10.0, abs=0.01)


def test_fix_polarity_flips_inverted_ecg(syn_apnea_record):
    """-ecg -> flipped True and output correlates > 0.99 with +ecg path."""
    from dataclasses import replace

    from nidra.signal.preprocess import preprocess

    normal = preprocess(syn_apnea_record)
    inverted = preprocess(replace(syn_apnea_record, ecg=-syn_apnea_record.ecg))
    assert inverted.flipped and not normal.flipped
    assert np.corrcoef(normal.ecg, inverted.ecg)[0, 1] > 0.99


def test_preprocess_resamples_ucddb_and_keeps_whole_minutes(syn_ucddb_record):
    from nidra.signal.preprocess import preprocess

    pre = preprocess(syn_ucddb_record)
    assert pre.fs == 100.0 and pre.native_fs == 128.0
    assert len(pre.ecg) == syn_ucddb_record.n_minutes * 6000


def _match(found, truth, tol):
    """Number of ``truth`` samples that have a ``found`` sample within ``tol`` samples."""
    idx = np.searchsorted(found, truth)
    left = found[np.clip(idx - 1, 0, len(found) - 1)]
    right = found[np.clip(idx, 0, len(found) - 1)]
    return int((np.minimum(np.abs(left - truth), np.abs(right - truth)) <= tol).sum())


@pytest.mark.parametrize("method", ["neurokit", "scipy"])
def test_rpeak_detection_f1(syn_apnea_record, method):
    """Against meta['true_rpeaks'] with 50-ms tolerance on clean minutes: F1 >= 0.99 for both 'neurokit' and
    'scipy' methods."""
    from nidra.signal.preprocess import preprocess
    from nidra.signal.rpeaks import detect_rpeaks

    pre = preprocess(syn_apnea_record)
    clean = _clean_minutes_mask(syn_apnea_record, len(pre.ecg))
    peaks = detect_rpeaks(pre.ecg, pre.fs, method)
    assert peaks.dtype == np.int64 and np.all(np.diff(peaks) > 0)
    truth = syn_apnea_record.meta["true_rpeaks"]
    truth = truth[clean[np.minimum(truth, len(clean) - 1)]]
    found = peaks[clean[np.minimum(peaks, len(clean) - 1)]]
    recall = _match(found, truth, 5) / len(truth)
    precision = _match(truth, found, 5) / len(found)
    assert 2 * recall * precision / (recall + precision) >= 0.99


def test_sqi_flatline_zero_clean_high(syn_apnea_record):
    """Minutes replaced by zeros -> SQI 0 and abstain; clean minutes median SQI >= 0.9."""
    from dataclasses import replace

    from nidra.signal.preprocess import preprocess
    from nidra.signal.quality import abstain_mask, beat_ok, minute_sqi, record_insufficient
    from nidra.signal.rpeaks import beat_template, clean_rr, detect_rpeaks, rr_series

    ecg = syn_apnea_record.ecg.copy()
    flat = [5, 6]
    for m in flat:
        ecg[m * 6000:(m + 1) * 6000] = 0.0
    pre = preprocess(replace(syn_apnea_record, ecg=ecg))
    peaks = detect_rpeaks(pre.ecg, pre.fs)
    t, rr = rr_series(peaks, pre.fs)
    valid = np.concatenate([[False], clean_rr(t, rr)])
    ok = beat_ok(pre.ecg, peaks, pre.fs, beat_template(pre.ecg, peaks, pre.fs), valid)
    sqi = minute_sqi(peaks, ok, pre.fs, len(pre.ecg) // 6000)
    assert sqi.dtype == np.float32
    assert np.all(sqi[flat] == 0) and abstain_mask(sqi)[flat].all()
    clean_minutes = [m for m in range(len(sqi)) if m not in flat and m not in syn_apnea_record.meta["noisy_minutes"]]
    assert np.median(sqi[clean_minutes]) >= 0.9
    assert record_insufficient(np.array([True] * 4 + [False] * 6)) and not record_insufficient(np.array([True] * 3 + [False] * 7))


def test_clean_rr_rejects_ectopic_like_jumps():
    """RR sequence with one 0.4 s beat among 0.9 s beats -> that beat (and only that) invalid."""
    from nidra.signal.rpeaks import clean_rr

    rr = np.full(20, 0.9)
    rr[10] = 0.4
    valid = clean_rr(np.cumsum(rr), rr)
    assert (~valid).nonzero()[0].tolist() == [10]
    assert not clean_rr(np.array([1.0]), np.array([2.5]))[0]  # outside [0.33, 2.0]


def test_r_amplitudes_and_template(syn_apnea_record):
    from nidra.signal.preprocess import preprocess
    from nidra.signal.rpeaks import beat_template, detect_rpeaks, r_amplitudes

    pre = preprocess(syn_apnea_record)
    peaks = detect_rpeaks(pre.ecg, pre.fs)
    amp = r_amplitudes(pre.ecg, peaks, pre.fs)
    assert len(amp) == len(peaks) and np.median(amp) > 0.3
    tmpl = beat_template(pre.ecg, peaks, pre.fs)
    assert len(tmpl) == 51 and abs(tmpl.mean()) < 1e-6 and tmpl.std() == pytest.approx(1.0)
    assert tmpl.argmax() == 25  # R peak at the centre


def test_one_8h_record_processes_fast():
    """Acceptance: an 8-h synthetic record goes through preprocess + R-peaks + SQI in < 60 s on CPU."""
    from nidra.data.synthetic import generate_recording
    from nidra.signal.preprocess import preprocess
    from nidra.signal.quality import beat_ok, minute_sqi
    from nidra.signal.rpeaks import beat_template, clean_rr, detect_rpeaks, rr_series

    rec = generate_recording("syn_long", 3, hours=8)
    t0 = time.time()
    pre = preprocess(rec)
    peaks = detect_rpeaks(pre.ecg, pre.fs)
    t, rr = rr_series(peaks, pre.fs)
    ok = beat_ok(pre.ecg, peaks, pre.fs, beat_template(pre.ecg, peaks, pre.fs),
                 np.concatenate([[False], clean_rr(t, rr)]))
    minute_sqi(peaks, ok, pre.fs, len(pre.ecg) // 6000)
    elapsed = time.time() - t0
    print(f"8-h synthetic record: signal stage {elapsed:.1f} s")
    assert elapsed < 60
