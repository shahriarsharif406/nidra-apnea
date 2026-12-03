"""SYNTHETIC ECG generator — FOR UNIT TESTS AND SMOKE TESTS ONLY.

Numbers produced from these signals are never results. Every Recording made here has
``data_source="synthetic"`` and the report generator refuses to print headline numbers from it.

Model of the signal (deliberately simple, deterministic given a seed):
- Beat times from an RR process: baseline RR ~ 0.9 s, respiratory sinus arrhythmia at the breathing rate
  (0.25 Hz), plus — inside "apnea" minutes — cyclic variation of heart rate (CVHR): RR lengthens during the
  ~30 s event and shortens at arousal, period 40–80 s.
- Beat shape: sum of Gaussians (P, Q, R, S, T) — McSharry-style, not the full ODE.
- Respiration modulates R amplitude (±10 %) at the breathing rate; amplitude modulation flattens in apnea.
- Noise: white noise + baseline wander; a configurable fraction of minutes gets heavy noise/flat line to
  exercise the SQI/abstain path.

Extra (not in the original skeleton): ``person_seed`` fixes the beat shape, breathing rate, resting heart rate
and demographics so two records can be "the same person on two nights" (used to exercise the subject-grouping
rules); ``fs=None`` picks 100 Hz (apnea-ecg style) or 128 Hz (ucddb style).
"""
from __future__ import annotations

import datetime as dt
import zlib
from pathlib import Path

import numpy as np

from nidra.data.types import STAGE_N1, STAGE_N2, STAGE_N3, STAGE_REM, STAGE_WAKE, Recording, RespEvent

# Inverse of nidra.data.ucddb.STAGE_CODE_MAP (normalised -> raw code written to _stage.txt).
_RAW_STAGE = {STAGE_WAKE: 0, STAGE_REM: 1, STAGE_N1: 2, STAGE_N2: 3, STAGE_N3: 4}
_RAW_EVENT = {"apnea_obstructive": "APNEA-O", "hypopnea_obstructive": "HYP-O"}


def _person(person_seed: int) -> dict:
    """Subject-level traits: identical for two records of the same synthetic person."""
    r = np.random.default_rng([person_seed, 12345])
    return {
        "rr_base": float(r.uniform(0.78, 1.05)), "resp_hz": float(r.uniform(0.20, 0.29)),
        "gauss_scale": r.normal(1.0, 0.15, 5).clip(0.6, 1.5), "t_shift": float(r.uniform(-0.02, 0.02)),
        "r_amp": float(r.uniform(1.0, 1.6)), "gain": float(r.uniform(0.6, 0.85)),
        "age": int(r.integers(25, 71)), "sex": "M" if r.random() < 0.8 else "F",
        "height_cm": int(r.integers(155, 191)), "weight_kg": int(r.integers(55, 111)),
    }


def _apnea_runs(n_min: int, fraction: float, rng: np.random.Generator) -> np.ndarray:
    """Boolean per minute; apnea runs have geometric lengths (mean 8 min), gaps sized to hit ``fraction``."""
    mask = np.zeros(n_min, dtype=bool)
    if fraction <= 0 or n_min == 0:
        return mask
    if fraction >= 1:
        return ~mask
    mean_apnea = 8.0
    mean_gap = mean_apnea * (1 - fraction) / fraction
    t = 0
    in_run = bool(rng.random() < fraction)
    while t < n_min:
        length = int(rng.geometric(1.0 / (mean_apnea if in_run else max(mean_gap, 1.0))))
        if in_run:
            mask[t:t + length] = True
        t += length
        in_run = not in_run
    return mask


def _runs_of(mask: np.ndarray) -> list[tuple[int, int]]:
    """(start_minute, end_minute_exclusive) of each True run."""
    padded = np.concatenate([[False], mask, [False]])
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])]


def _cvhr_curve(mask: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """RR modulation (seconds) on a 1-Hz grid plus (onset_s, duration_s) of each synthetic respiratory event.

    Inside every apnea run one cycle of length P (40–80 s) repeats: heart rate slows during the event and speeds
    up at the arousal (sum of two harmonics). One event starts at the beginning of each cycle.
    """
    n_s = len(mask) * 60
    curve = np.zeros(n_s)
    events: list[tuple[float, float]] = []
    for a, b in _runs_of(mask):
        period = float(rng.uniform(40, 80))
        amp = float(rng.uniform(0.10, 0.17))
        t = np.arange(a * 60, b * 60)
        phase = (t - a * 60) / period
        curve[a * 60:b * 60] = amp * (np.sin(2 * np.pi * phase) + 0.5 * np.sin(4 * np.pi * phase))
        onset = a * 60 + 2.0
        while onset < b * 60:
            dur = float(min(int(rng.uniform(15, 40)), period - 6))
            events.append((float(round(onset)), dur))
            onset += period
    smooth = np.convolve(curve, np.ones(15) / 15, mode="same")  # soften run edges
    return smooth, events


def _beat_times(n_s: float, person: dict, cvhr: np.ndarray, gate: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Beat times: baseline RR + respiratory sinus arrhythmia + slow drift + CVHR + beat-to-beat jitter."""
    drift = np.convolve(rng.normal(0, 0.03, int(n_s) + 120), np.ones(60) / 60, mode="same")
    grid = np.arange(len(cvhr))
    times, t = [], 0.6
    while t < n_s - 0.6:
        times.append(t)
        k = min(int(t), len(grid) - 1)
        rsa = 0.04 * np.sin(2 * np.pi * person["resp_hz"] * t) * (1 - 0.6 * gate[k])
        rr = person["rr_base"] + rsa + drift[k] + cvhr[k] + rng.normal(0, 0.012)
        t += float(np.clip(rr, 0.45, 1.6))
    return np.asarray(times)


def _render_ecg(times: np.ndarray, n: int, fs: float, person: dict, gate: np.ndarray,
                rng: np.random.Generator) -> np.ndarray:
    """Sum of Gaussian P/Q/R/S/T waves at every beat, R amplitude modulated by breathing (flat during apnea)."""
    ecg = np.zeros(n)
    mu = np.array([-0.16, -0.03, 0.0, 0.03, 0.25 + person["t_shift"]])
    sigma = np.array([0.025, 0.010, 0.012, 0.012, 0.05])
    amp = person["gauss_scale"] * np.array([0.15, -0.12, person["r_amp"], -0.25, 0.30])
    half = int(0.5 * fs)
    for t in times:
        c = int(round(t * fs))
        lo, hi = max(c - half, 0), min(c + half, n)
        tt = np.arange(lo, hi) / fs - t
        k = min(int(t), len(gate) - 1)
        resp = 1 + 0.10 * np.sin(2 * np.pi * person["resp_hz"] * t) * (1 - 0.8 * gate[k])
        ecg[lo:hi] += resp * (amp[:, None] * np.exp(-0.5 * ((tt[None, :] - mu[:, None]) / sigma[:, None]) ** 2)).sum(0)
    t_axis = np.arange(n) / fs
    ecg += 0.10 * np.sin(2 * np.pi * 0.15 * t_axis + rng.uniform(0, 6.28)) + 0.05 * np.sin(2 * np.pi * 0.05 * t_axis)
    ecg += rng.normal(0, 0.015, n)
    return ecg


def _make_noisy(ecg: np.ndarray, fs: float, n_min: int, fraction: float, rng: np.random.Generator) -> list[int]:
    """Replace a random subset of minutes by heavy broadband noise (3 of 4) or a flat line (1 of 4)."""
    k = int(round(fraction * n_min))
    minutes = sorted(int(m) for m in rng.choice(n_min, size=k, replace=False)) if k else []
    spm = int(round(60 * fs))
    for i, m in enumerate(minutes):
        seg = slice(m * spm, (m + 1) * spm)
        ecg[seg] = 0.0 if i % 4 == 3 else rng.normal(0, 0.5, spm)
    return minutes


def _stage_sequence(n_epochs: int) -> np.ndarray:
    """Simple hypnogram: 10 min wake, then 90-min cycles N1-N2-N3-N2-REM (30-s epochs, normalised codes)."""
    cycle = [(STAGE_N1, 10), (STAGE_N2, 70), (STAGE_N3, 50), (STAGE_N2, 20), (STAGE_REM, 30)]
    seq = [STAGE_WAKE] * 20
    while len(seq) < n_epochs:
        for stage, epochs in cycle:
            seq += [stage] * epochs
    return np.asarray(seq[:n_epochs], dtype=np.int8)


def generate_recording(record_id: str, seed: int, hours: float = 1.0, fs: float | None = None,
                       apnea_minute_fraction: float = 0.3, noisy_minute_fraction: float = 0.05,
                       style: str = "apnea-ecg", person_seed: int | None = None) -> Recording:
    """Make one synthetic night.

    Apnea minutes come in runs (geometric run lengths, mean 8 min) so the label sequence looks realistic.
    style "apnea-ecg": fs=100, minute_labels set, events None.
    style "ucddb": fs=128, events (alternating obstructive apnea/hypopnea, 10–40 s) placed inside apnea runs,
    stages (simple W->N2->N3->REM cycle, 30-s epochs), minute_labels derived from events.
    Returns Recording with data_source="synthetic", dataset = style, meta {"synthetic": True,
    "true_rpeaks": sample indices} (ground-truth R-peaks for detector tests).
    Same (record_id, seed, args) -> bit-identical output.
    """
    if style not in ("apnea-ecg", "ucddb"):
        raise ValueError(f"style must be 'apnea-ecg' or 'ucddb', got {style!r}")
    fs = float(fs if fs is not None else (100.0 if style == "apnea-ecg" else 128.0))
    rng = np.random.default_rng([seed, zlib.crc32(record_id.encode())])
    person = _person(person_seed if person_seed is not None else int(rng.integers(1 << 30)))
    n_min = int(hours * 60)
    n = int(n_min * 60 * fs)
    mask = _apnea_runs(n_min, apnea_minute_fraction, rng)
    cvhr, cycles = _cvhr_curve(mask, rng)
    gate = np.convolve(np.repeat(mask, 60).astype(float), np.ones(15) / 15, mode="same")
    times = _beat_times(n_min * 60, person, cvhr, gate, rng)
    ecg = _render_ecg(times, n, fs, person, gate, rng) * person["gain"]
    noisy = _make_noisy(ecg, fs, n_min, noisy_minute_fraction, rng)

    meta = {"synthetic": True, "true_rpeaks": np.round(times * fs).astype(np.int64), "noisy_minutes": noisy,
            "age": person["age"], "sex": person["sex"], "height_cm": person["height_cm"],
            "weight_kg": person["weight_kg"]}
    kwargs: dict = {}
    if style == "apnea-ecg":
        labels = mask.astype(np.int8)
        meta["ahi_doc"] = float(round(0.6 * labels.mean() * 60 + rng.normal(0, 1.0), 1))  # fake, only to exercise the mapping path
    else:
        kinds = ["apnea_obstructive", "hypopnea_obstructive"]
        events = [RespEvent(on, du, kinds[i % 2], _RAW_EVENT[kinds[i % 2]]) for i, (on, du) in enumerate(cycles)]
        from nidra.eval.ahi import events_to_minute_labels

        labels = events_to_minute_labels(events, n_min)
        start = dt.datetime(2000, 1, 1, int(rng.integers(21, 24)), int(rng.integers(0, 60)), 0)
        kwargs = {"events": events, "stages": _stage_sequence(int(n_min * 2)), "start_time": start}
    return Recording(record_id=record_id, dataset=style, data_source="synthetic", ecg=ecg.astype(np.float32),
                     fs=fs, minute_labels=labels, meta=meta, **kwargs)


def _info_line(rec: Recording) -> str:
    m = rec.meta
    return f"{rec.record_id}  {m['age']}  {m['sex']}  {m['height_cm']}  {m['weight_kg']}  {m.get('ahi_doc', 0.0)}"


def write_apnea_ecg_like(rec: Recording, out_dir: str | Path) -> None:
    """Write ``<id>.hea/.dat`` (wfdb.wrsamp, fmt 16) and ``<id>.apn`` (wfdb.wrann, symbols A/N at each minute
    start) plus an ``additional-information.txt`` line, so nidra.data.apnea_ecg can read it back."""
    import wfdb

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    wfdb.wrsamp(rec.record_id, fs=int(rec.fs), units=["mV"], sig_name=["ECG"], p_signal=rec.ecg[:, None].astype(float),
                fmt=["16"], adc_gain=[200.0], baseline=[0], write_dir=str(out))
    spm = int(round(60 * rec.fs))
    labels = rec.minute_labels
    wfdb.wrann(rec.record_id, "apn", np.arange(len(labels)) * spm, np.where(labels == 1, "A", "N"),
               write_dir=str(out))
    info = out / "additional-information.txt"
    header = "Record  Age  Sex  Height  Weight  AHI"
    lines = [ln for ln in (info.read_text().splitlines() if info.exists() else []) if ln.strip() and not ln.startswith("Record")]
    lines = [ln for ln in lines if ln.split()[0] != rec.record_id] + [_info_line(rec)]
    info.write_text("\n".join([header] + sorted(lines)) + "\n")


def _write_edf(path: Path, rec: Recording) -> None:
    """Minimal EDF writer: channel 0 "ECG" (uV, int16), channel 1 a dummy flat channel; 1-s data records."""
    fs = int(rec.fs)
    n_rec = len(rec.ecg) // fs
    ecg_uv = rec.ecg[:n_rec * fs].astype(float) * 1000.0
    pmax = 5000.0
    dig = np.clip(np.round(ecg_uv / pmax * 32767), -32768, 32767).astype("<i2").reshape(n_rec, fs)
    dummy = np.zeros((n_rec, fs), dtype="<i2")
    start = rec.start_time or dt.datetime(2000, 1, 1, 23, 0, 0)

    def f(text: str, width: int) -> bytes:
        return text.ljust(width)[:width].encode("ascii")

    ns = 2
    head = (f("0", 8) + f("synthetic patient", 80) + f("synthetic recording", 80) + f(start.strftime("%d.%m.%y"), 8)
            + f(start.strftime("%H.%M.%S"), 8) + f(str(256 + ns * 256), 8) + f("", 44) + f(str(n_rec), 8)
            + f("1", 8) + f(str(ns), 4))
    per = lambda vals, w: b"".join(f(v, w) for v in vals)  # noqa: E731
    head += (per(["ECG", "Dummy"], 16) + per(["", ""], 80) + per(["uV", "uV"], 8) + per(["-5000", "-5000"], 8)
             + per(["5000", "5000"], 8) + per(["-32768", "-32768"], 8) + per(["32767", "32767"], 8)
             + per(["", ""], 80) + per([str(fs), str(fs)], 8) + per(["", ""], 32))
    with open(path, "wb") as fh:
        fh.write(head)
        fh.write(np.concatenate([dig, dummy], axis=1).tobytes())


def write_ucddb_like(rec: Recording, out_dir: str | Path) -> None:
    """Write ``<id>.rec`` (minimal EDF writer, ECG channel labelled "ECG", plus one dummy channel),
    ``<id>_respevt.txt`` and ``<id>_stage.txt`` in the same layout the UCDDB parser expects, and append the id
    to ``RECORDS``. The text layout here IS our assumption about UCDDB [UNVERIFIED U5/U6]; if verify_data.py
    shows the real layout differs, fix the parser AND this writer together."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    _write_edf(out / f"{rec.record_id}.rec", rec)
    start = rec.start_time
    lines = ["Time      Type      Duration(s)"]
    for ev in rec.events or []:
        clock = (start + dt.timedelta(seconds=ev.onset_s)).strftime("%H:%M:%S")
        lines.append(f"{clock}  {ev.raw_type}  {ev.duration_s:.0f}")
    (out / f"{rec.record_id}_respevt.txt").write_text("\n".join(lines) + "\n")
    (out / f"{rec.record_id}_stage.txt").write_text("\n".join(str(_RAW_STAGE[int(s)]) for s in rec.stages) + "\n")
    records = out / "RECORDS"
    ids = set(records.read_text().split()) if records.exists() else set()
    records.write_text("\n".join(sorted(ids | {rec.record_id})) + "\n")


def write_verified_stamp_is_forbidden() -> None:
    """Documentation-only guard: this module must never write ``.nidra_verified.json``. A test greps for it.

    Only scripts/download_data.py, after SHA-256 verification against PhysioNet, may create that stamp; it is the
    one thing that lets nidra.data.registry label data "physionet".
    """
    raise RuntimeError("synthetic data can never be stamped as verified PhysioNet data")
