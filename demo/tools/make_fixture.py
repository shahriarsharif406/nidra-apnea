"""Generate the DEVELOPMENT FIXTURE for the demo UI (demo/data-fixture/).

Everything here is invented to exercise the UI: data_source='synthetic', synthetic_watermark=true.
None of these numbers is a result. Validates against docs/schemas/*.schema.json.
Run:  python3 demo/tools/make_fixture.py
"""
import json, math, random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "demo" / "data-fixture"
rng = random.Random(7)

ENV = {"schema_version": "1.0", "nidra_version": "0.0.0-fixture", "dataset": ["apnea-ecg", "ucddb"],
       "data_source": "synthetic", "protocol": None, "git_commit": "nogit", "git_dirty": False, "seed": 7,
       "config_hash": "0" * 64, "config_path": "demo/tools/make_fixture.py",
       "created_utc": "2026-12-03T00:00:00Z", "python": "fixture", "packages": {}}


def env(dataset, protocol):
    e = dict(ENV); e["dataset"] = dataset; e["protocol"] = protocol; return e


def ci(p, lo, hi, n=None):
    d = {"point": p, "lo": lo, "hi": hi, "B": 2000, "method": "FIXTURE (invented)"}
    if n: d["n_clusters"] = n
    return d


def sev(ahi):
    return "normal" if ahi < 5 else "mild" if ahi < 15 else "moderate" if ahi < 30 else "severe"


def make_night(rid, dataset, protocol, ahi_ref, n_min, quality=0.92, bias=0.0, noisy_frac=0.04, seed=0):
    r = random.Random(seed)
    frac = min(0.85, ahi_ref / 60.0 + 0.05) if ahi_ref is not None else 0.3
    label = [0] * n_min
    t = 5
    while t < n_min - 5:
        if r.random() < frac * 0.16:
            L = r.randint(2, 7)
            for k in range(L):
                if t + k < n_min: label[t + k] = 1
            t += L + r.randint(1, 5)
        else:
            t += 1
    prob, abst, sqi, hr, edr = [], [], [], [], []
    for i in range(n_min):
        noisy = r.random() < noisy_frac or (n_min * 0.55 < i < n_min * 0.55 + 6 and quality < 0.8)
        s = max(0.0, min(1.0, r.gauss(0.95 if not noisy else 0.45, 0.04)))
        base = 0.78 if label[i] else 0.14
        p = base + r.gauss(0, 0.17) - bias * (1 if label[i] else 0)
        p = max(0.0, min(1.0, p))
        prob.append(round(p, 3)); sqi.append(round(s, 2)); abst.append(1 if s < 0.70 else 0)
        hr.append(round(62 + 6 * math.sin(i / 9) + (7 if label[i] else 0) + r.gauss(0, 1.2), 1))
        edr.append(round(1.0 + (0.04 if label[i] else 0.22) * math.sin(i * 1.9) + r.gauss(0, 0.03), 3))
    thr = 0.41
    pos = [i for i in range(n_min) if not abst[i] and prob[i] >= thr]
    ok = [i for i in range(n_min) if not abst[i]]
    cov = round(len(ok) / n_min, 3)
    hrs = len(ok) / 60.0
    ami_hat = round(len(pos) / hrs, 1) if hrs else None
    ami_ref = round(sum(label) / (n_min / 60.0), 1)
    tp = sum(1 for i in ok if label[i] and prob[i] >= thr); P = sum(1 for i in ok if label[i])
    tn = sum(1 for i in ok if not label[i] and prob[i] < thr); N = len(ok) - P
    acc = round((tp + tn) / max(1, len(ok)), 3)
    status = "ok" if cov >= 0.70 else "insufficient_signal"
    ahi_hat = None
    sev_hat = None
    if dataset == "ucddb" and status == "ok":
        ahi_hat = round(ami_hat * 0.82 + 1.0, 1); sev_hat = sev(ahi_hat)
    summary = {"n_minutes": n_min, "coverage": cov, "status": status, "ami_ref": ami_ref,
               "ami_hat": ami_hat if status == "ok" else None,
               "ahi_ref": ahi_ref if dataset == "ucddb" else None, "ahi_hat": ahi_hat,
               "severity_ref": sev(ahi_ref) if dataset == "ucddb" else None, "severity_hat": sev_hat,
               "minute_accuracy": acc, "minute_sensitivity": round(tp / P, 3) if P else None,
               "minute_specificity": round(tn / N, 3) if N else None}
    # synthetic ECG snippets
    def ecg(n, hr_bpm, amp):
        fs = 100; beat = 60 / hr_bpm; mv = []; rp = []
        nb = 0
        for i in range(n):
            tt = (i / fs) % beat
            v = 0.02 * math.sin(2 * math.pi * 0.3 * i / fs)
            v += 0.12 * math.exp(-((tt - 0.18) ** 2) / 0.0016)   # P
            v += amp * math.exp(-((tt - 0.40) ** 2) / 0.00016)  # R
            v -= 0.12 * math.exp(-((tt - 0.37) ** 2) / 0.0003)
            v += 0.25 * math.exp(-((tt - 0.65) ** 2) / 0.004)   # T
            v += r.gauss(0, 0.006)
            mv.append(round(v, 3))
        for b in range(int(n / fs / beat) + 1):
            idx = int(round((b * beat + 0.40) * fs))
            if idx < n: rp.append(idx)
        return mv, rp
    a_mv, a_rp = ecg(3000, 71, 1.05); n_mv, n_rp = ecg(1500, 60, 1.0)
    first_pos = next((i for i in range(n_min) if label[i]), 10)
    snippets = [{"kind": "apnea", "start_s": float(first_pos * 60), "fs": 100, "mv": a_mv, "rpeaks": a_rp},
                {"kind": "normal", "start_s": 600.0, "fs": 100, "mv": n_mv, "rpeaks": n_rp}]
    note = ("FIXTURE (invented data) - " + ("E1: model trained only on Apnea-ECG" if protocol == "E1"
            else "H1 repeat 0 fold 2: subject group not in training"))
    return {"envelope": env(dataset, protocol), "record_id": rid, "dataset": dataset, "protocol": protocol,
            "held_out_note": note, "minute_s": 60, "threshold": thr,
            "minutes": {"t_min": list(range(n_min)), "prob": prob, "label": label, "abstain": abst, "sqi": sqi,
                        "hr_bpm": hr, "edr": edr, "stage": None}, "summary": summary,
            "ecg_snippets": snippets, "failure_codes": []}


# (id, dataset, protocol, ahi_ref, minutes, bias, noisy, forced failure codes)
SPEC = [
    ("fx-ucddb-01", "ucddb", "E1", 2.1, 420, 0.0, 0.03, []),
    ("fx-ucddb-02", "ucddb", "E1", 9.4, 450, 0.0, 0.04, []),
    ("fx-ucddb-03", "ucddb", "E1", 22.8, 470, 0.05, 0.04, []),
    ("fx-ucddb-04", "ucddb", "E1", 41.6, 440, 0.0, 0.05, []),
    ("fx-ucddb-05", "ucddb", "E1", 33.0, 460, 0.55, 0.05, ["F1", "F2"]),   # false reassurance
    ("fx-ucddb-06", "ucddb", "E1", 6.2, 430, 0.0, 0.40, ["F3"]),            # abstained
    ("fx-ae-a01", "apnea-ecg", "H1", None, 480, 0.0, 0.03, []),
    ("fx-ae-b02", "apnea-ecg", "H1", None, 485, 0.05, 0.03, []),
    ("fx-ae-x07", "apnea-ecg", "H1", None, 470, 0.4, 0.05, ["F4"]),
]

nights, mnights = {}, []
for k, (rid, ds, pr, ahi, n, bias, noisy, codes) in enumerate(SPEC):
    q = 0.7 if "F3" in codes else 0.95
    night = make_night(rid, ds, pr, ahi, n, quality=q, bias=bias, noisy_frac=noisy, seed=100 + k)
    if "F3" in codes:
        night["summary"]["status"] = "insufficient_signal"; night["summary"]["ahi_hat"] = None
        night["summary"]["severity_hat"] = None; night["summary"]["ami_hat"] = None
    night["failure_codes"] = codes
    nights[rid] = night
    mnights.append({"record_id": rid, "dataset": ds, "protocol": pr, "file": f"nights/{rid}.json",
                    "severity_ref": sev(ahi) if ahi is not None else None, "has_failure": bool(codes)})

(OUT / "nights").mkdir(parents=True, exist_ok=True)
for rid, nt in nights.items():
    (OUT / "nights" / f"{rid}.json").write_text(json.dumps(nt, separators=(",", ":")))

# --- ahi_ucddb (25 invented records) ---
recs = []
r2 = random.Random(3)
ahi_refs = [1.4, 2.6, 3.3, 4.8, 5.5, 6.9, 8.4, 9.8, 11.0, 13.2, 14.1, 16.5, 18.2, 21.0, 24.4, 27.9, 29.5, 31.8, 36.0, 44.5, 52.0, 58.3, 19.5, 7.7, 12.5]
for i, a in enumerate(ahi_refs):
    h = max(0.0, a * 0.8 + r2.gauss(1.5, 4.5))
    st = "insufficient_signal" if i == 7 else "ok"
    recs.append({"record_id": f"fx-ucddb-{i+1:02d}", "ahi_ref": a, "ahi_hat": None if st != "ok" else round(h, 1),
                 "ahi_hat_recal": None if st != "ok" else round(h * 1.05 + 0.4, 1), "severity_ref": sev(a),
                 "severity_hat": None if st != "ok" else sev(h), "tst_h": round(r2.uniform(5.2, 7.6), 2),
                 "coverage": 0.62 if st != "ok" else round(r2.uniform(0.82, 0.99), 2), "status": st})
sc = [r for r in recs if r["status"] == "ok"]
labs = ["normal", "mild", "moderate", "severe"]
conf = [[0] * 4 for _ in range(4)]
for r in sc: conf[labs.index(r["severity_ref"])][labs.index(r["severity_hat"])] += 1
tp = sum(1 for r in sc if r["ahi_ref"] >= 15 and r["ahi_hat"] >= 15); fn = sum(1 for r in sc if r["ahi_ref"] >= 15 and r["ahi_hat"] < 15)
fp = sum(1 for r in sc if r["ahi_ref"] < 15 and r["ahi_hat"] >= 15); tn = sum(1 for r in sc if r["ahi_ref"] < 15 and r["ahi_hat"] < 15)
mae = sum(abs(r["ahi_ref"] - r["ahi_hat"]) for r in sc) / len(sc)
ahi_json = {"envelope": env("ucddb", "E1"), "mapping": {"a": 1.0, "b": 0.0, "source": "identity"}, "records": recs,
            "mae": ci(round(mae, 1), round(mae - 2.3, 1), round(mae + 2.9, 1), 24),
            "mae_recal": ci(round(mae * 0.9, 1), round(mae * 0.9 - 2.0, 1), round(mae * 0.9 + 2.5, 1), 24),
            "bland_altman": {"bias": ci(-3.1, -6.0, -0.4, 24), "loa_lo": -17.8, "loa_hi": 11.6, "prop_bias_slope": -0.2, "n": len(sc)},
            "severity": {"labels": labs, "confusion": conf, "kappa_linear": ci(0.51, 0.27, 0.72, 24)},
            "screen15": {"tp": tp, "fn": fn, "fp": fp, "tn": tn,
                         "sensitivity": ci(round(tp / max(1, tp + fn), 3), 0.52, 0.91, 24),
                         "specificity": ci(round(tn / max(1, tn + fp), 3), 0.58, 0.96, 24)},
            "minute_metrics": {"auroc": ci(0.82, 0.76, 0.87, 24), "sensitivity": ci(0.71, 0.62, 0.79, 24),
                               "specificity": ci(0.80, 0.74, 0.86, 24), "accuracy": ci(0.77, 0.72, 0.82, 24)}}
# --- leakage ---
def m(a, s, sp, ac, w): return {"auroc": ci(a, a - w, min(1, a + w)), "accuracy": ci(ac, ac - w, min(1, ac + w)),
                                "sensitivity": ci(s, s - w * 1.4, min(1, s + w * 1.4)), "specificity": ci(sp, sp - w, min(1, sp + w))}
leak = {"envelope": env("apnea-ecg", None), "n_records": 70, "n_minutes": 34000, "n_subject_groups": 66,
        "protocols": [
            {"id": "L1", "name": "Random-minute 5-fold", "leaks": True, "why": "Neighbouring overlapping minutes of the same night land in both train and test.", "metrics": m(0.97, 0.91, 0.92, 0.92, 0.004)},
            {"id": "L2", "name": "Official a/b/c to x split", "leaks": True, "why": "Some 'x' nights are second nights of people already in the training records.", "metrics": m(0.93, 0.85, 0.88, 0.87, 0.012)},
            {"id": "H1", "name": "Subject-grouped 5-fold x3", "leaks": False, "why": "Every person in a test fold is entirely absent from training.", "metrics": m(0.86, 0.74, 0.80, 0.78, 0.03)},
            {"id": "H1_record", "name": "Record-grouped 5-fold (sensitivity check)", "leaks": False, "why": "Each record is its own group; ignores repeat subjects.", "metrics": m(0.87, 0.75, 0.81, 0.79, 0.03)}],
        "gaps": [{"from": "L1", "to": "H1", "metric": "auroc", "ci": ci(0.11, 0.07, 0.15)},
                 {"from": "L2", "to": "H1", "metric": "auroc", "ci": ci(0.07, 0.03, 0.11)}]}
# --- calibration ---
bins = [i / 10 for i in range(10)]
def rel(skew): return {"bin_lo": bins, "bin_hi": [b + 0.1 for b in bins], "mean_pred": [b + 0.05 for b in bins],
                       "frac_pos": [max(0, min(1, b + 0.05 + skew * math.sin(b * 6))) for b in bins],
                       "count": [3000, 2200, 1500, 1100, 900, 800, 700, 650, 600, 500], "ece": 0.04}
def rc(): return {"sqi_cut": [0.5, 0.6, 0.7, 0.8, 0.9], "coverage": [1.0, 0.97, 0.93, 0.86, 0.74], "error": [0.24, 0.22, 0.20, 0.18, 0.16]}
calib = {"envelope": env("apnea-ecg", None), "abstain_threshold": 0.70, "reliability": {"H1": rel(0.03), "E1": rel(-0.05)}, "risk_coverage": {"H1": rc(), "E1": rc()}}
# --- failures ---
codes = {"F1": "Severity class crosses the AHI-15 boundary", "F2": "|AHI_hat - AHI_ref| > 15 events/h",
         "F3": "Recording abstained (> 30 % of minutes noisy)", "F4": "Apnea-ECG per-record minute accuracy < 0.60 under H1"}
fails = {"envelope": env("ucddb", "E1"), "codes": codes, "cases": [
    {"record_id": "fx-ucddb-05", "dataset": "ucddb", "protocol": "E1", "codes": ["F1", "F2"], "direction": "false_reassurance",
     "ahi_ref": 33.0, "ahi_hat": nights["fx-ucddb-05"]["summary"]["ahi_hat"],
     "explanation": "FIXTURE TEXT. Placeholder: the real explanation is written by a human in failure_notes.yaml.", "night_file": "nights/fx-ucddb-05.json"},
    {"record_id": "fx-ucddb-06", "dataset": "ucddb", "protocol": "E1", "codes": ["F3"], "direction": None,
     "ahi_ref": 6.2, "ahi_hat": None, "explanation": "FIXTURE TEXT. Too many noisy minutes, so no AHI was given.", "night_file": "nights/fx-ucddb-06.json"},
    {"record_id": "fx-ae-x07", "dataset": "apnea-ecg", "protocol": "H1", "codes": ["F4"], "direction": None,
     "ahi_ref": None, "ahi_hat": None, "explanation": "FIXTURE TEXT. Minute accuracy under 0.60 on this night.", "night_file": "nights/fx-ae-x07.json"}]}
# --- manifest ---
def nl(c): return {"point": None, "lo": None, "hi": None}
man = {"envelope": env(["apnea-ecg", "ucddb"], None), "synthetic_watermark": True, "protocol_commit": "fixture",
       "headline": {"auroc_L1": leak["protocols"][0]["metrics"]["auroc"], "auroc_L2": leak["protocols"][1]["metrics"]["auroc"],
                    "auroc_H1": leak["protocols"][2]["metrics"]["auroc"], "auroc_gap_L1_H1": leak["gaps"][0]["ci"],
                    "ucddb_ahi_mae": ahi_json["mae"], "ucddb_sens15": ahi_json["screen15"]["sensitivity"],
                    "ucddb_spec15": ahi_json["screen15"]["specificity"], "n_ucddb_scored": len(sc), "n_ucddb_insufficient": 25 - len(sc)},
       "criteria": [{"id": "C1", "text": "H1 minute AUROC CI lower bound >= 0.80", "status": "NOT EVALUATED", "value": None},
                    {"id": "C2", "text": "E1 sensitivity for AHI >= 15 >= 0.85 with specificity >= 0.50", "status": "NOT EVALUATED", "value": None},
                    {"id": "C3", "text": "H1 ECE <= 0.05", "status": "NOT EVALUATED", "value": None},
                    {"id": "C4", "text": "H1 M2 - B1 AUROC gap CI excludes 0", "status": "NOT EVALUATED", "value": None}],
       "nights": mnights, "files": {"leakage": "leakage.json", "ahi_ucddb": "ahi_ucddb.json", "calibration": "calibration.json", "failures": "failures.json"},
       "attribution": ["FIXTURE: no real recordings are shown. Real runs credit the PhysioNet Apnea-ECG Database (Penzel et al. 2000, ODC-By 1.0), the PhysioNet UCDDB, and Goldberger et al. 2000."]}
for name, obj in [("manifest", man), ("leakage", leak), ("ahi_ucddb", ahi_json), ("calibration", calib), ("failures", fails)]:
    (OUT / f"{name}.json").write_text(json.dumps(obj, separators=(",", ":"), allow_nan=False))

# --- validate ---
try:
    import jsonschema
    from referencing import Registry, Resource
    reg = Registry()
    for p in (ROOT / "docs" / "schemas").glob("*.json"):
        s = json.loads(p.read_text()); reg = reg.with_resource(s["$id"], Resource.from_contents(s))
    def val(obj, sid): jsonschema.Draft202012Validator(json.loads((ROOT / "docs/schemas" / sid).read_text()), registry=reg).validate(obj)
    val(man, "manifest.schema.json"); val(leak, "leakage.schema.json"); val(ahi_json, "ahi_ucddb.schema.json")
    val(calib, "calibration.schema.json"); val(fails, "failures.schema.json")
    for nt in nights.values(): val(nt, "night.schema.json")
    print("fixture validates against schemas")
except ImportError:
    print("jsonschema missing; skipped validation")
