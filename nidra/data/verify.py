"""Check every [UNVERIFIED] fact U1-U7 of EVAL_PROTOCOL.md §2 against the downloaded PhysioNet files.

Each check returns {"id", "claim", "status": "held" | "failed" | "not_checkable", "observed": {...}}.
Nothing here guesses: if a file is missing the check is "not_checkable"; if the data disagree with the claim it
is "failed" and ``observed`` shows what was found, so the human can fix the parser (and the synthetic writer
with it) and record the change in EVAL_PROTOCOL.md "Deviations".
"""
from __future__ import annotations

import logging
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from nidra.data import apnea_ecg, ucddb
from nidra.data.registry import is_verified
from nidra.data.subjects import LITERATURE_GROUPS, template_similarity

log = logging.getLogger(__name__)

CLAIMS = {
    "U1": "Apnea-ECG: all 70 records have a .apn file (incl. x01-x35) and are 100 Hz single-lead",
    "U2": "Apnea-ECG additional-information.txt holds per-record age, sex, height, weight (and maybe AHI/AI/HI)",
    "U3": "UCDDB has 25 records ucddbNNN listed in RECORDS",
    "U4": "UCDDB .rec is EDF with exactly one channel labelled ECG, sampled at 128 Hz",
    "U5": "UCDDB _respevt.txt: clock time, event type, duration; origin = EDF start; no events after the recording",
    "U6": "UCDDB _stage.txt: one integer code per 30-s epoch; codes are the ones in STAGE_CODE_MAP",
    "U7": "Apnea-ECG subject overlap {x07,a05,a10,a20}: members exist and their ECG templates agree",
}


def _result(uid: str, status: str, observed: dict[str, Any]) -> dict[str, Any]:
    return {"id": uid, "claim": CLAIMS[uid], "status": status, "observed": observed}


def _not_checkable(uid: str, why: str) -> dict[str, Any]:
    return _result(uid, "not_checkable", {"reason": why})


def check_u1(root: Path) -> dict[str, Any]:
    import wfdb

    present = apnea_ecg.list_records(root)
    expected = apnea_ecg.RELEASED + apnea_ecg.WITHHELD
    rows, bad = {}, []
    for rid in present:
        hdr = wfdb.rdheader(str(root / rid))
        has_apn = (root / f"{rid}.apn").exists()
        n_min = int(hdr.sig_len // int(round(60 * hdr.fs)))
        rows[rid] = {"fs": float(hdr.fs), "n_sig": int(hdr.n_sig), "has_apn": has_apn, "n_minutes": n_min}
        if hdr.fs != 100 or hdr.n_sig != 1 or not has_apn:
            bad.append(rid)
    missing = sorted(set(expected) - set(present))
    ok = not missing and not bad
    return _result("U1", "held" if ok else "failed",
                   {"n_present": len(present), "missing": missing, "records_failing": bad, "per_record": rows})


def check_u2(root: Path) -> dict[str, Any]:
    path = root / "additional-information.txt"
    if not path.exists():
        return _result("U2", "failed", {"reason": "additional-information.txt not found"})
    raw = path.read_text(encoding="utf-8", errors="replace").splitlines()
    info = apnea_ecg.load_additional_info(root)
    needed = {"age", "sex", "height_cm", "weight_kg"}
    found = set(info.columns) if len(info) else set()
    # Review fix: columns are mapped by token position, so a header with unit tokens such as "(min)" would shift
    # every value one column silently. Plausible adult ranges catch that instead of reporting "held".
    ranges = {"age": (18, 100), "height_cm": (130, 215), "weight_kg": (35, 250)}
    out_of_range = {col: sorted(info.index[(info[col] < lo) | (info[col] > hi)].tolist())
                    for col, (lo, hi) in ranges.items() if col in found}
    if "sex" in found:
        out_of_range["sex"] = sorted(info.index[~info["sex"].isin(["M", "F"]) & info["sex"].notna()].tolist())
    out_of_range = {k: v for k, v in out_of_range.items() if v}
    observed = {"columns_found": sorted(found), "n_records_covered": int(len(info)),
                "records_covered": sorted(info.index.tolist()), "has_ahi": "ahi_doc" in found,
                "values_out_of_plausible_range": out_of_range, "first_15_lines": raw[:15]}
    return _result("U2", "held" if needed <= found and not out_of_range else "failed", observed)


def check_u3(root: Path) -> dict[str, Any]:
    ids = ucddb.list_records(root)
    return _result("U3", "held" if len(ids) == 25 else "failed", {"n_records": len(ids), "ids": ids})


def check_u4(root: Path) -> dict[str, Any]:
    rows, bad = {}, []
    for rid in ucddb.list_records(root):
        h = ucddb.read_edf_header(root / f"{rid}.rec")
        ecg = [i for i, lab in enumerate(h["labels"]) if "ecg" in lab.lower()]
        rows[rid] = {"labels": h["labels"], "ecg_channels": [h["labels"][i] for i in ecg],
                     "ecg_fs": [h["fs"][i] for i in ecg], "units": [h["units"][i] for i in ecg],
                     "start": h["start"].isoformat()}
        if len(ecg) != 1 or h["fs"][ecg[0]] != 128.0:
            bad.append(rid)
    fs_seen = sorted({f for r in rows.values() for f in r["ecg_fs"]})
    return _result("U4", "held" if rows and not bad else "failed",
                   {"records_failing": bad, "ecg_fs_seen": fs_seen, "per_record": rows})


def check_u5(root: Path) -> dict[str, Any]:
    types: Counter = Counter()
    examples: list[str] = []
    beyond: dict[str, int] = {}
    errors: dict[str, str] = {}
    for rid in ucddb.list_records(root):
        h = ucddb.read_edf_header(root / f"{rid}.rec")
        duration_s = h["n_records"] * h["record_s"]
        try:
            events = ucddb.parse_respevt(root / f"{rid}_respevt.txt", h["start"])
        except ValueError as exc:
            errors[rid] = str(exc)
            continue
        types.update(e.raw_type for e in events)
        beyond_n = sum(1 for e in events if e.onset_s > duration_s + 60)
        if beyond_n:
            beyond[rid] = beyond_n
        if len(examples) < 5:
            examples += (root / f"{rid}_respevt.txt").read_text(errors="replace").splitlines()[:5 - len(examples)]
    unknown = sorted(t for t in types if t.upper() not in ucddb.EVENT_TYPE_MAP)
    ok = not errors and not beyond and bool(types)
    return _result("U5", "held" if ok else "failed",
                   {"event_types": dict(types), "types_not_in_EVENT_TYPE_MAP": unknown, "example_lines": examples,
                    "events_after_recording_end": beyond, "parse_errors": errors})


def check_u6(root: Path) -> dict[str, Any]:
    codes: Counter = Counter()
    mismatch: dict[str, int] = {}
    for rid in ucddb.list_records(root):
        h = ucddb.read_edf_header(root / f"{rid}.rec")
        raw_codes = [int(tok) for ln in (root / f"{rid}_stage.txt").read_text().splitlines()
                     for tok in ln.split()[:1] if tok.lstrip("-").isdigit()]
        codes.update(raw_codes)
        epochs = int(h["n_records"] * h["record_s"] // 30)
        mismatch[rid] = len(raw_codes) - epochs
    unknown = sorted(c for c in codes if c not in ucddb.STAGE_CODE_MAP)
    worst = max((abs(v) for v in mismatch.values()), default=0)
    ok = bool(codes) and not unknown and worst <= 2
    return _result("U6", "held" if ok else "failed",
                   {"stage_codes": {str(k): v for k, v in sorted(codes.items())}, "codes_not_in_map": unknown,
                    "epoch_count_minus_expected": mismatch, "worst_abs_mismatch_epochs": worst})


def _template(root: Path, rid: str, cfg: dict[str, Any]) -> np.ndarray:
    """Beat template of one Apnea-ECG record through the production signal path."""
    from nidra.signal.preprocess import preprocess
    from nidra.signal.rpeaks import beat_template, detect_rpeaks

    rec = apnea_ecg.load_record(root, rid, "physionet")
    pre = preprocess(rec, cfg["signal"]["target_fs"], tuple(cfg["signal"]["band_hz"]))
    return beat_template(pre.ecg, detect_rpeaks(pre.ecg, pre.fs, cfg["signal"]["rpeak_method"]), pre.fs)


def check_u7(root: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    present = set(apnea_ecg.list_records(root))
    members = sorted(next(iter(LITERATURE_GROUPS)))
    missing = [m for m in members if m not in present]
    if missing:
        return _result("U7", "failed", {"members_missing": missing})
    others = [r for r in sorted(present) if r not in members][:12]  # fixed, deterministic comparison set
    tmpl = {r: _template(root, r, cfg) for r in members + others}
    within = {f"{a}~{b}": template_similarity(tmpl[a], tmpl[b]) for i, a in enumerate(members) for b in members[i + 1:]}
    baseline = [template_similarity(tmpl[a], tmpl[b]) for i, a in enumerate(others) for b in others[i + 1:]]
    base_med = float(np.median(baseline))
    ok = all(v > base_med for v in within.values())
    return _result("U7", "held" if ok else "failed",
                   {"within_group_template_r": within, "other_pairs_template_r_median": base_med,
                    "other_pairs_template_r_p5_p95": [float(np.percentile(baseline, 5)),
                                                      float(np.percentile(baseline, 95))],
                    "note": "held = every within-group r exceeds the median r of unrelated pairs; if the "
                            "unrelated-pair r is already above subjects.template_r the template rule over-merges"})


def run_verification(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Run U1..U7; a dataset that is not downloaded/verified makes its checks 'not_checkable'."""
    ae_root, uc_root = Path(cfg["data"]["apnea_ecg_root"]), Path(cfg["data"]["ucddb_root"])
    out: list[dict[str, Any]] = []
    for uid, fn, root, args in [("U1", check_u1, ae_root, ()), ("U2", check_u2, ae_root, ()),
                                ("U3", check_u3, uc_root, ()), ("U4", check_u4, uc_root, ()),
                                ("U5", check_u5, uc_root, ()), ("U6", check_u6, uc_root, ()),
                                ("U7", check_u7, ae_root, (cfg,))]:
        if not is_verified(root):
            out.append(_not_checkable(uid, f"{root} is not downloaded/verified (python scripts/download_data.py)"))
            continue
        try:
            out.append(fn(root, *args))
        except Exception as exc:  # noqa: BLE001 - any parser surprise is itself a finding
            log.exception("check %s crashed", uid)
            out.append(_result(uid, "failed", {"error": f"{type(exc).__name__}: {exc}"}))
    return out
