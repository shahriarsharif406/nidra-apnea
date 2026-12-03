"""Per-minute signal-quality index (SQI) and abstention (EVAL_PROTOCOL §9)."""
from __future__ import annotations

import numpy as np

from nidra.signal.rpeaks import _row_corr


def beat_ok(ecg: np.ndarray, peaks: np.ndarray, fs: float, template: np.ndarray,
            rr_valid: np.ndarray, min_corr: float = 0.80) -> np.ndarray:
    """Boolean per beat: beat window correlates with ``template`` at r >= min_corr AND the RR ending at this
    beat is valid (``rr_valid`` aligned so beat 0 has no RR -> False)."""
    peaks = np.asarray(peaks)
    half = (len(template) - 1) // 2
    ok = np.zeros(len(peaks), dtype=bool)
    inside = (peaks >= half) & (peaks < len(ecg) - half)
    if not inside.any() or np.std(template) == 0:
        return ok
    beats = ecg[peaks[inside][:, None] + np.arange(-half, half + 1)[None, :]].astype(np.float64)
    corr = _row_corr(beats, np.asarray(template, dtype=np.float64))
    ok[inside] = (corr >= min_corr) & np.asarray(rr_valid, dtype=bool)[inside]
    return ok


def minute_sqi(peaks: np.ndarray, ok: np.ndarray, fs: float, n_minutes: int, min_beats: int = 30) -> np.ndarray:
    """float32 per minute: (# ok beats in minute) / (# detected beats in minute); 0.0 if fewer than
    ``min_beats`` detected beats (covers flat line / lead-off)."""
    spm = int(round(60 * fs))
    minute = np.asarray(peaks) // spm
    in_range = minute < n_minutes
    total = np.bincount(minute[in_range], minlength=n_minutes)
    good = np.bincount(minute[in_range & np.asarray(ok, dtype=bool)], minlength=n_minutes)
    sqi = np.where(total >= min_beats, good / np.maximum(total, 1), 0.0)
    return sqi.astype(np.float32)


def abstain_mask(sqi: np.ndarray, threshold: float = 0.70) -> np.ndarray:
    """True where sqi < threshold."""
    return np.asarray(sqi) < threshold


def record_insufficient(abstain: np.ndarray, max_fraction: float = 0.30) -> bool:
    """True if more than ``max_fraction`` of minutes abstain -> record reported as "insufficient_signal"."""
    abstain = np.asarray(abstain, dtype=bool)
    return bool(len(abstain) and abstain.mean() > max_fraction)
