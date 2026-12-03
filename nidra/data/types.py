"""Shared data types. Every loader returns ``Recording``; nothing downstream touches raw files."""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

# Normalised sleep-stage codes (per 30-s epoch). Dataset-specific codes are mapped in the loaders.
STAGE_WAKE, STAGE_N1, STAGE_N2, STAGE_N3, STAGE_REM, STAGE_UNKNOWN = 0, 1, 2, 3, 4, -1
SLEEP_STAGES = (STAGE_N1, STAGE_N2, STAGE_N3, STAGE_REM)

EventKind = Literal["apnea_obstructive", "apnea_central", "apnea_mixed", "apnea_unspecified",
                    "hypopnea_obstructive", "hypopnea_central", "hypopnea_mixed", "hypopnea_unspecified",
                    "other"]


@dataclass(frozen=True)
class RespEvent:
    """One scored respiratory event.

    onset_s: seconds from recording start (after midnight wrap handling).
    duration_s: event length in seconds.
    kind: normalised kind; "other" (e.g. periodic breathing, desaturation-only) is NOT counted in AHI.
    raw_type: the string as written in the source file (kept for audit).
    """
    onset_s: float
    duration_s: float
    kind: EventKind
    raw_type: str

    @property
    def counts_for_ahi(self) -> bool:
        return self.kind != "other"


@dataclass(frozen=True)
class Recording:
    """One overnight recording, already reduced to a single ECG lead.

    record_id: "a01", "x07", "ucddb002", "syn_a01", ...
    dataset: "apnea-ecg" | "ucddb" (synthetic data imitating a dataset keeps that name but data_source differs).
    data_source: "physionet" only if loaded from a checksum-verified PhysioNet download, else "synthetic".
    ecg: float32 1-D array in mV at sampling rate ``fs`` (as stored; resampling happens in nidra.signal).
    fs: sampling frequency in Hz.
    start_time: wall-clock start (UCDDB, needed for event alignment); None if unknown.
    minute_labels: int8 per 60-s epoch, 1 = apnea/hypopnea minute, 0 = normal, -1 = unlabelled; None if absent.
    events: respiratory events (UCDDB / synthetic); None for Apnea-ECG.
    stages: int8 per 30-s epoch in normalised codes above; None if absent.
    meta: free dict (age, sex, height_cm, weight_kg, ahi_doc, lead_note, ecg_channel_label, ...).
    """
    record_id: str
    dataset: str
    data_source: str
    ecg: np.ndarray
    fs: float
    start_time: dt.datetime | None = None
    minute_labels: np.ndarray | None = None
    events: list[RespEvent] | None = None
    stages: np.ndarray | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def n_minutes(self) -> int:
        """Number of complete 60-s epochs in the ECG."""
        return int(len(self.ecg) // int(round(self.fs * 60)))
