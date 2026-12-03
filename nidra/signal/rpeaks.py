"""R-peak detection and beat-level series (RR intervals, R amplitudes, templates)."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def detect_rpeaks(ecg: np.ndarray, fs: float, method: str = "neurokit") -> np.ndarray:
    """R-peak sample indices (int64, strictly increasing).

    method "neurokit": ``neurokit2.ecg_peaks(ecg, sampling_rate=fs, method="neurokit")``, processed in
    30-min chunks with 5-s overlap (dedupe peaks within 0.2 s) to keep memory flat.
    method "scipy": fallback — Pan-Tompkins-like: derivative, square, 150-ms moving integration,
    scipy.signal.find_peaks(distance=0.3*fs, height=adaptive median+k*MAD), then refine to local max of |ecg|
    within ±50 ms. Used if neurokit2 import fails; the method actually used is returned via logging and
    recorded in the feature-table metadata.
    """
    if method == "neurokit":
        try:
            import neurokit2  # noqa: F401
        except ImportError:
            logger.warning("neurokit2 not importable; falling back to the scipy detector")
            method = "scipy"
    if method == "scipy":
        return _detect_scipy(np.asarray(ecg, dtype=np.float64), fs)
    if method != "neurokit":
        raise ValueError(f"unknown R-peak method {method!r}")
    chunk, overlap = int(30 * 60 * fs), int(5 * fs)
    found: list[np.ndarray] = []
    for start in range(0, len(ecg), chunk):
        lo, hi = max(start - overlap, 0), min(start + chunk + overlap, len(ecg))
        found.append(_detect_neurokit(np.asarray(ecg[lo:hi], dtype=np.float64), fs) + lo)
    peaks = np.sort(np.concatenate(found)) if found else np.array([], dtype=np.int64)
    return _dedupe(peaks, int(0.2 * fs))


def rr_series(peaks: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """(t_s, rr_s): rr[i] = (peaks[i+1]-peaks[i])/fs, timestamped at peaks[i+1]/fs."""
    peaks = np.asarray(peaks, dtype=np.int64)
    return peaks[1:] / fs, np.diff(peaks) / fs


def clean_rr(t: np.ndarray, rr: np.ndarray, lo: float = 0.33, hi: float = 2.0,
             max_rel_change: float = 0.30) -> np.ndarray:
    """Boolean valid mask: lo <= rr <= hi and |rr - median of 5 neighbours| / median < max_rel_change.
    Downstream features use only valid RR (no interpolation of invalid beats into features)."""
    rr = np.asarray(rr, dtype=float)
    if len(rr) == 0:
        return np.zeros(0, dtype=bool)
    local = pd.Series(rr).rolling(5, center=True, min_periods=1).median().to_numpy()
    in_range = (rr >= lo) & (rr <= hi)
    smooth = np.abs(rr - local) / local < max_rel_change
    return in_range & smooth


def r_amplitudes(ecg: np.ndarray, peaks: np.ndarray, fs: float) -> np.ndarray:
    """R amplitude per beat = ecg[peak] - median(ecg[peak-0.2s : peak-0.05s]) (local baseline in PR segment).
    This beat-amplitude series is the ECG-derived respiration (EDR) signal."""
    peaks = np.asarray(peaks)
    base_idx = peaks[:, None] + np.arange(-int(0.2 * fs), -int(0.05 * fs) + 1)[None, :]
    base = np.median(ecg[np.clip(base_idx, 0, len(ecg) - 1)], axis=1)
    return (ecg[np.clip(peaks, 0, len(ecg) - 1)] - base).astype(np.float64)


def beat_template(ecg: np.ndarray, peaks: np.ndarray, fs: float, half_window_s: float = 0.25,
                  max_beats: int = 2000) -> np.ndarray:
    """Median beat (z-scored) over up to ``max_beats`` beats with clean neighbouring RR; length
    2*round(half_window_s*fs)+1. Used for SQI (template correlation) and subject fingerprints."""
    half = int(round(half_window_s * fs))
    length = 2 * half + 1
    peaks = np.asarray(peaks)
    if len(peaks) < 3:
        return np.zeros(length)
    _, rr = rr_series(peaks, fs)
    valid_rr = clean_rr(peaks[1:] / fs, rr)
    beat_clean = np.zeros(len(peaks), dtype=bool)
    beat_clean[1:-1] = valid_rr[:-1] & valid_rr[1:]  # both the RR before and after this beat are plausible
    inside = (peaks >= half) & (peaks < len(ecg) - half)
    cand = peaks[beat_clean & inside]
    if len(cand) == 0:
        return np.zeros(length)
    if len(cand) > max_beats:
        cand = cand[np.linspace(0, len(cand) - 1, max_beats).astype(int)]
    beats = ecg[cand[:, None] + np.arange(-half, half + 1)[None, :]].astype(np.float64)
    first = np.median(beats, axis=0)
    # second pass: keep the better-matching half of the beats, so noisy stretches do not shape the template
    corr = _row_corr(beats, first)
    best = beats[corr >= np.median(corr)]
    tmpl = np.median(best, axis=0) if len(best) else first
    sd = tmpl.std()
    return (tmpl - tmpl.mean()) / sd if sd > 0 else np.zeros(length)


def _row_corr(rows: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Pearson correlation of every row with ``ref`` (0 where a row or ref is constant)."""
    r = rows - rows.mean(axis=1, keepdims=True)
    t = ref - ref.mean()
    denom = np.sqrt((r ** 2).sum(axis=1) * (t ** 2).sum())
    with np.errstate(invalid="ignore", divide="ignore"):
        out = (r @ t) / denom
    return np.where(np.isfinite(out), out, 0.0)


def _dedupe(peaks: np.ndarray, min_gap: int) -> np.ndarray:
    """Drop any peak closer than ``min_gap`` samples to the previously kept one (chunk-overlap duplicates)."""
    if len(peaks) == 0:
        return peaks.astype(np.int64)
    keep = [peaks[0]]
    for p in peaks[1:]:
        if p - keep[-1] >= min_gap:
            keep.append(p)
    return np.asarray(keep, dtype=np.int64)


def _detect_neurokit(x: np.ndarray, fs: float) -> np.ndarray:
    """NeuroKit2 R-peaks for one chunk; a chunk it cannot process (e.g. all zeros) yields no peaks."""
    import neurokit2 as nk

    if np.ptp(x) == 0:
        return np.zeros(0, dtype=np.int64)
    try:
        _, info = nk.ecg_peaks(x, sampling_rate=int(round(fs)), method="neurokit")
    except Exception as exc:  # noqa: BLE001 - neurokit raises assorted errors on pathological chunks
        logger.warning("neurokit2 failed on a chunk (%s); chunk skipped", exc)
        return np.zeros(0, dtype=np.int64)
    return np.asarray(info["ECG_R_Peaks"], dtype=np.int64)


def _detect_scipy(x: np.ndarray, fs: float) -> np.ndarray:
    """Pan-Tompkins-like detector: derivative -> square -> 150-ms moving integration -> adaptive threshold."""
    from scipy import signal

    if np.ptp(x) == 0:
        return np.zeros(0, dtype=np.int64)
    d = np.diff(x, prepend=x[0])
    win = max(int(0.15 * fs), 1)
    energy = np.convolve(d ** 2, np.ones(win) / win, mode="same")
    med = np.median(energy)
    mad = np.median(np.abs(energy - med)) + 1e-12
    cand, _ = signal.find_peaks(energy, distance=int(0.3 * fs), height=med + 6 * mad)
    half = int(0.05 * fs)
    refined = []
    for c in cand:
        lo, hi = max(c - 2 * half, 0), min(c + 2 * half + 1, len(x))
        refined.append(lo + int(np.argmax(np.abs(x[lo:hi]))))
    return _dedupe(np.asarray(sorted(refined), dtype=np.int64), int(0.2 * fs))


def resolve_method(method: str) -> str:
    """The detector that will really run: "neurokit" silently becomes "scipy" if neurokit2 is not installed."""
    if method == "neurokit":
        try:
            import neurokit2  # noqa: F401
        except ImportError:
            return "scipy"
    return method
