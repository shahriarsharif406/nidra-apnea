"""Cyclic variation of heart rate (CVHR) — the classical ECG apnea marker (basis of baseline B1)."""
from __future__ import annotations

import numpy as np
from scipy import signal

from nidra.features.hrv import lomb_band_powers

CVHR_FEATURES = ["cvhr_vlf_log", "cvhr_peak_freq", "cvhr_cycles", "hr_swing_bpm"]


def window_cvhr_features(t_rr: np.ndarray, rr: np.ndarray, valid: np.ndarray, t0: float, t1: float,
                         band: tuple[float, float] = (0.01, 0.05)) -> dict[str, float]:
    """CVHR features over a (default 5-min) window:
    - cvhr_vlf_log: log10 Lomb-Scargle power of HR (bpm) in ``band`` (+1e-6) — the B1 baseline's single input.
    - cvhr_peak_freq: frequency of the max in ``band`` (Hz).
    - cvhr_cycles: number of HR rise-fall cycles with 25–120 s spacing and >= 6 bpm amplitude, on HR
      resampled to 2 Hz (linear) and smoothed 5 s; peaks via find_peaks(prominence=6).
    - hr_swing_bpm: 95th - 5th percentile of HR in window.
    NaN if < 30 valid RR."""
    nan = float("nan")
    out = {name: nan for name in CVHR_FEATURES}
    t_rr, rr = np.asarray(t_rr), np.asarray(rr)
    use = (t_rr >= t0) & (t_rr < t1) & np.asarray(valid, dtype=bool)
    if use.sum() < 30:
        return out
    t, hr = t_rr[use], 60.0 / rr[use]
    grid = np.arange(band[0], band[1] + 1e-9, 0.001)
    # peak frequency uses the same Lomb-Scargle density as the band power (see hrv.lomb_band_powers)
    pgram = signal.lombscargle(t, hr - hr.mean(), 2 * np.pi * grid, normalize=False)
    power = lomb_band_powers(t, hr, {"vlf": band}, f_grid=grid)["vlf"]
    out["cvhr_vlf_log"] = float(np.log10(power + 1e-6))
    out["cvhr_peak_freq"] = float(grid[int(np.argmax(pgram))])
    out["hr_swing_bpm"] = float(np.percentile(hr, 95) - np.percentile(hr, 5))
    t2 = np.arange(t[0], t[-1], 0.5)  # HR on a regular 2-Hz grid (linear between valid beats)
    if len(t2) < 60:
        out["cvhr_cycles"] = 0.0
        return out
    smooth = np.convolve(np.interp(t2, t, hr), np.ones(10) / 10, mode="same")  # 5-s moving average
    peaks, _ = signal.find_peaks(smooth, prominence=6.0, distance=50)           # >= 25 s apart, >= 6 bpm swing
    spacing = np.diff(peaks) * 0.5
    out["cvhr_cycles"] = float(np.sum((spacing >= 25) & (spacing <= 120)))
    return out
