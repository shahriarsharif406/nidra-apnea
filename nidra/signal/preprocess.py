"""ECG preprocessing shared by both datasets.

Cross-dataset mapping (explicit, EVAL_PROTOCOL §2):
- UCDDB ECG (native fs, docs say 128 Hz [UNVERIFIED U4]) is resampled to 100 Hz with polyphase filtering
  (128 -> 100 = up 25 / down 32) so every feature is computed at the Apnea-ECG rate.
- Both are band-passed 0.5–40 Hz (zero-phase).
- Lead placement differs between cohorts; polarity is auto-corrected and amplitude-dependent features
  (EDR) are normalised per record, so absolute gain/lead differences cancel to first order. Residual
  morphology differences are a stated limitation.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from nidra.data.types import Recording


@dataclass(frozen=True)
class PreprocessedECG:
    """ecg: float32 at fs (=target fs); flipped: polarity was inverted; native_fs: fs before resampling."""
    record_id: str
    ecg: np.ndarray
    fs: float
    native_fs: float
    flipped: bool


def bandpass(ecg: np.ndarray, fs: float, lo: float = 0.5, hi: float = 40.0, order: int = 3) -> np.ndarray:
    """Zero-phase Butterworth band-pass (scipy.signal.butter(output="sos") + sosfiltfilt). NaNs -> 0 first."""
    from scipy import signal

    x = np.nan_to_num(np.asarray(ecg, dtype=np.float64))
    sos = signal.butter(order, [lo, min(hi, fs / 2 * 0.98)], btype="band", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, x)


def resample_to(ecg: np.ndarray, fs_in: float, fs_out: float = 100.0) -> np.ndarray:
    """Polyphase resample (scipy.signal.resample_poly) using the exact rational ratio from
    fractions.Fraction(fs_out/fs_in).limit_denominator(1000). No-op if fs_in == fs_out.
    Output length == round(len(ecg) * fs_out / fs_in) (+/- 1, trim/pad with edge value to make it exact)."""
    from fractions import Fraction

    from scipy import signal

    n_out = int(round(len(ecg) * fs_out / fs_in))
    if fs_in == fs_out:
        return np.asarray(ecg)
    ratio = Fraction(fs_out / fs_in).limit_denominator(1000)
    y = signal.resample_poly(np.asarray(ecg, dtype=np.float64), ratio.numerator, ratio.denominator)
    if len(y) > n_out:
        return y[:n_out]
    return np.pad(y, (0, n_out - len(y)), mode="edge")


def fix_polarity(ecg: np.ndarray, fs: float) -> tuple[np.ndarray, bool]:
    """Flip sign if the dominant QRS deflection is negative: compare median of the 99.5th percentile vs
    |0.5th percentile| over 10-s windows. Returns (signal, flipped)."""
    win = int(10 * fs)
    n_win = len(ecg) // win
    if n_win == 0:
        return ecg, False
    blocks = np.asarray(ecg[:n_win * win], dtype=np.float64).reshape(n_win, win)
    upper = np.median(np.percentile(blocks, 99.5, axis=1))
    lower = np.median(np.abs(np.percentile(blocks, 0.5, axis=1)))
    if lower > upper:
        return -ecg, True
    return ecg, False


def preprocess(rec: Recording, target_fs: float = 100.0, band: tuple[float, float] = (0.5, 40.0)) -> PreprocessedECG:
    """bandpass at native fs -> resample to target_fs -> fix_polarity. Length must stay a whole number of
    minutes' worth (truncate trailing partial minute)."""
    x = bandpass(rec.ecg, rec.fs, band[0], band[1])
    x = resample_to(x, rec.fs, target_fs)
    x, flipped = fix_polarity(x, target_fs)
    n_keep = int(len(x) // int(round(60 * target_fs))) * int(round(60 * target_fs))
    return PreprocessedECG(record_id=rec.record_id, ecg=x[:n_keep].astype(np.float32), fs=target_fs,
                           native_fs=rec.fs, flipped=flipped)
