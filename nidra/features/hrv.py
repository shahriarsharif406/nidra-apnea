"""HRV features from valid RR intervals inside a time window [t0, t1) seconds."""
from __future__ import annotations

import numpy as np

HRV_FEATURES = ["rr_mean", "rr_median", "sdnn", "rmssd", "pnn50", "rr_iqr", "rr_range",
                "hr_mean_bpm", "lf_power", "hf_power", "lf_hf", "vlf_power", "n_valid_rr"]


def lomb_band_powers(t: np.ndarray, x: np.ndarray, bands: dict[str, tuple[float, float]],
                     f_grid: np.ndarray | None = None) -> dict[str, float]:
    """Band powers of an unevenly sampled series via scipy.signal.lombscargle (mean removed,
    normalize=False; convert to power spectral density consistently). Default grid 0.005–0.5 Hz, 0.0025 Hz step.
    Returns NaN for a band if len(x) < 10."""
    from scipy import signal

    nan = float("nan")
    t, x = np.asarray(t, dtype=float), np.asarray(x, dtype=float)
    if len(x) < 10 or np.ptp(t) <= 0:
        return {name: nan for name in bands}
    grid = np.arange(0.005, 0.5 + 1e-9, 0.0025) if f_grid is None else np.asarray(f_grid, dtype=float)
    pgram = signal.lombscargle(t, x - x.mean(), 2 * np.pi * grid, normalize=False)
    # unnormalised periodogram of a sine of amplitude A peaks at A^2*N/4; *2/N gives its variance A^2/2, and
    # *duration turns that into a density in x^2/Hz so that sum(psd * df) over a band is the band's variance.
    psd = pgram * 2.0 / len(x) * float(np.ptp(t))
    df = float(np.mean(np.diff(grid))) if len(grid) > 1 else 1.0
    return {name: float(psd[(grid >= lo) & (grid < hi)].sum() * df) for name, (lo, hi) in bands.items()}


def window_hrv_features(t_rr: np.ndarray, rr: np.ndarray, valid: np.ndarray, t0: float, t1: float) -> dict[str, float]:
    """All HRV_FEATURES for valid RR with t0 <= t < t1. Bands: vlf 0.01–0.04, lf 0.04–0.15, hf 0.15–0.40 Hz.
    rmssd/pnn50 use only successive pairs where both RR are valid. Fewer than 10 valid RR -> all NaN except
    n_valid_rr."""
    nan = float("nan")
    t_rr, rr, valid = np.asarray(t_rr), np.asarray(rr), np.asarray(valid, dtype=bool)
    in_win = (t_rr >= t0) & (t_rr < t1)
    use = in_win & np.asarray(valid, dtype=bool)
    out = {name: nan for name in HRV_FEATURES}
    out["n_valid_rr"] = float(use.sum())
    if use.sum() < 10:
        return out
    ms = rr[use] * 1000.0
    pair = in_win[1:] & valid[1:] & valid[:-1]  # successive RR pairs where both are valid
    d = np.diff(rr)[pair] * 1000.0
    q1, q3 = np.percentile(ms, [25, 75])
    out.update(rr_mean=float(ms.mean()), rr_median=float(np.median(ms)), sdnn=float(ms.std(ddof=1)),
               rmssd=float(np.sqrt(np.mean(d ** 2))) if len(d) else nan,
               pnn50=float(np.mean(np.abs(d) > 50.0)) if len(d) else nan,
               rr_iqr=float(q3 - q1), rr_range=float(ms.max() - ms.min()),
               hr_mean_bpm=float(np.mean(60000.0 / ms)))
    p = lomb_band_powers(t_rr[use], ms, {"vlf": (0.01, 0.04), "lf": (0.04, 0.15), "hf": (0.15, 0.40)})
    out.update(vlf_power=p["vlf"], lf_power=p["lf"], hf_power=p["hf"],
               lf_hf=p["lf"] / p["hf"] if p["hf"] > 0 else nan)
    return out
