"""ECG-derived respiration (EDR) features from the R-amplitude series and the RR series (RSA)."""
from __future__ import annotations

import numpy as np
from scipy import signal

from nidra.features.hrv import lomb_band_powers

RESP_BAND = (0.1, 0.5)   # Hz, 6-30 breaths/min
SLOW_BAND = (0.01, 0.05)  # Hz, apnea / recovery cycling
EDR_FEATURES = ["edr_std", "edr_resp_power", "edr_slow_power", "edr_resp_rate_bpm",
                "edr_resp_regularity", "rsa_coherence"]


def window_edr_features(t_beats: np.ndarray, amp: np.ndarray, valid: np.ndarray,
                        t_rr: np.ndarray, rr: np.ndarray, t0: float, t1: float) -> dict[str, float]:
    """EDR features over [t0, t1):
    - amp is divided by the record's median R amplitude BEFORE calling (done in build.py) -> gain-free.
    - edr_std: std of normalised amplitude.
    - edr_resp_power: power 0.1–0.5 Hz (breathing); edr_slow_power: 0.01–0.05 Hz (apnea/recovery cycling).
    - edr_resp_rate_bpm: 60 * peak frequency in 0.1–0.5 Hz.
    - edr_resp_regularity: peak power / total 0.1–0.5 Hz power (drops when breathing stops/changes).
    - rsa_coherence: magnitude-squared coherence between 4-Hz-resampled RR and EDR, averaged in 0.1–0.5 Hz
      (scipy.signal.coherence, nperseg=64 s).
    NaN where < 30 valid beats."""
    nan = float("nan")
    out = {name: nan for name in EDR_FEATURES}
    t_beats, amp = np.asarray(t_beats), np.asarray(amp)
    use = (t_beats >= t0) & (t_beats < t1) & np.asarray(valid, dtype=bool) & np.isfinite(amp)
    if use.sum() < 30:
        return out
    t, a = t_beats[use], amp[use]
    out["edr_std"] = float(a.std(ddof=1))
    bands = {"resp": RESP_BAND, "slow": SLOW_BAND}
    p = lomb_band_powers(t, a, bands)
    out["edr_resp_power"], out["edr_slow_power"] = p["resp"], p["slow"]
    grid = np.arange(RESP_BAND[0], RESP_BAND[1] + 1e-9, 0.005)
    pgram = signal.lombscargle(t, a - a.mean(), 2 * np.pi * grid, normalize=False)
    total = pgram.sum()
    out["edr_resp_rate_bpm"] = float(60.0 * grid[int(np.argmax(pgram))])
    out["edr_resp_regularity"] = float(pgram.max() / total) if total > 0 else nan
    out["rsa_coherence"] = _rsa_coherence(t, a, np.asarray(t_rr), np.asarray(rr), t0, t1)
    return out


def _rsa_coherence(t_amp: np.ndarray, amp: np.ndarray, t_rr: np.ndarray, rr: np.ndarray,
                   t0: float, t1: float) -> float:
    """Mean magnitude-squared coherence (0.1-0.5 Hz) between 4-Hz RR and 4-Hz EDR: high when the heart-rate
    oscillation (respiratory sinus arrhythmia) and the R-amplitude oscillation share the breathing rhythm."""
    use = (t_rr >= t0) & (t_rr < t1)
    if use.sum() < 30 or t1 - t0 < 64:
        return float("nan")
    lo = max(t_amp[0], t_rr[use][0])
    hi = min(t_amp[-1], t_rr[use][-1])
    grid = np.arange(lo, hi, 0.25)
    if len(grid) < 256:
        return float("nan")
    rr4, amp4 = np.interp(grid, t_rr[use], rr[use]), np.interp(grid, t_amp, amp)
    f, cxy = signal.coherence(rr4, amp4, fs=4.0, nperseg=256)
    band = (f >= RESP_BAND[0]) & (f <= RESP_BAND[1])
    return float(cxy[band].mean())
