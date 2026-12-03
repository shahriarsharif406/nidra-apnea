"""Whole pipeline on synthetic data via the real CLI. Proves: it runs, outputs have envelopes, nothing
synthetic can become a headline."""
import json
import re
import subprocess
import sys

import pandas as pd
import pytest

from conftest import ROOT


@pytest.fixture(scope="module")
def smoke(tmp_path_factory):
    """Run the smoke config once into a temp dir (all paths redirected so the repo stays clean)."""
    t = tmp_path_factory.mktemp("smoke")
    sets = [f"paths.results_dir={t / 'res'}", f"data.cache_dir={t / 'cache'}",
            f"data.apnea_ecg_root={t / 'ae'}", f"data.ucddb_root={t / 'uc'}", f"demo.out_dir={t / 'demo'}"]
    cmd = [sys.executable, "-m", "nidra.run_all", "--config", str(ROOT / "configs" / "smoke.yaml")]
    for s in sets:
        cmd += ["--set", s]
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=900)
    return t, proc, cmd


@pytest.mark.slow
def test_run_all_smoke(smoke):
    """python -m nidra.run_all --config configs/smoke.yaml (results dir redirected to tmp via --set) ->
    exit code 3 (synthetic report); every results/*.json envelope data_source == 'synthetic' and
    config_hash identical across files; REPORT.md title contains 'SYNTHETIC' and no digit appears in the
    metric tables; oof files contain every labelled minute exactly once per repeat."""
    t, proc, _ = smoke
    assert proc.returncode == 3, proc.stdout[-2000:]
    res = t / "res"
    for name in ["data_verification", "apnea_ecg_subject_groups", "leakage", "h1_models", "external_ucddb",
                 "failures", "run_log"]:
        assert (res / f"{name}.json").exists(), name
    for f in ["external_ucddb_per_record.csv", "oof_apnea_ecg_L1.csv.gz", "oof_apnea_ecg_H1.csv.gz",
              "oof_ucddb_E1.csv.gz", "REPORT.md", "models/final_M2.joblib", "figures/leakage_gap.png"]:
        assert (res / f).exists(), f
    docs = [json.loads(p.read_text()) for p in res.glob("*.json")]
    assert {d["envelope"]["data_source"] for d in docs} == {"synthetic"}
    assert len({d["envelope"]["config_hash"] for d in docs}) == 1
    report = (res / "REPORT.md").read_text()
    assert report.splitlines()[0].startswith("# SYNTHETIC")
    for line in report.splitlines():
        if line.startswith("|") and not set(line) <= set("|-: "):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if re.fullmatch(r"[CU]\d", cells[0]):  # criteria rows quote the pre-registered bars, not results
                continue
            # protocol/model ids (L1, H1, B1) and the clinical cut-off 15 are labels, not results
            cleaned = [re.sub(r"\b[A-Z]{1,2}\d\b|\b15\b|95%", "", c) for c in cells[1:] if not c.startswith(("F", "C"))]
            assert not any(re.search(r"\d", c) for c in cleaned), line
    oof = pd.read_csv(res / "oof_apnea_ecg_H1.csv.gz")
    assert (oof.groupby(["repeat", "record_id", "minute"]).size() == 1).all()
    n = len(oof[oof.repeat == 0])
    assert all(len(oof[oof.repeat == r]) == n for r in oof.repeat.unique())
    l1 = pd.read_csv(res / "oof_apnea_ecg_L1.csv.gz")
    assert len(l1) == n and not l1.duplicated(["record_id", "minute"]).any()


@pytest.mark.slow
def test_demo_export_refuses_synthetic_without_flag(smoke):
    """export_demo on smoke results raises SyntheticDataError; with allow_synthetic=True writes to
    demo/data_synthetic with synthetic_watermark true and every file validates against docs/schemas."""
    from nidra.config import load_config
    from nidra.export.demo_json import export_demo
    from nidra.provenance import SyntheticDataError

    t, _, cmd = smoke
    cfg = load_config(ROOT / "configs" / "smoke.yaml", [a for a in cmd[6::2]])
    with pytest.raises(SyntheticDataError):
        export_demo(t / "res", t / "demo", cfg)
    assert not (t / "demo").exists()
    with pytest.raises(ValueError):  # synthetic output may never land in demo/data
        export_demo(t / "res", t / "demo" / "data", cfg, allow_synthetic=True)
    paths = export_demo(t / "res", t / "demo" / "data_synthetic", cfg, allow_synthetic=True)
    man = json.loads((t / "demo" / "data_synthetic" / "manifest.json").read_text())
    assert man["synthetic_watermark"] is True and len(paths) >= 6
    listed = {n["file"] for n in man["nights"]}
    fails = json.loads((t / "demo" / "data_synthetic" / "failures.json").read_text())
    for c in fails["cases"]:
        assert c["night_file"] is None or (c["night_file"].startswith("nights/") and c["night_file"] in listed)
    leak = json.loads((t / "demo" / "data_synthetic" / "leakage.json").read_text())
    gap = next(g for g in leak["gaps"] if g["from"] == "L1" and g["metric"] == "auroc")
    p = {x["id"]: x["metrics"]["auroc"]["point"] for x in leak["protocols"]}
    assert gap["ci"]["point"] == pytest.approx(p["L1"] - p["H1"], abs=0.02)  # sign convention: L1 minus H1


@pytest.mark.slow
def test_check_results_provenance_script_fails_on_synthetic(smoke):
    """scripts/check_results_provenance.py on smoke results -> exit 1."""
    t, _, _ = smoke
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "check_results_provenance.py"), str(t / "res")],
                       capture_output=True, text=True)
    assert r.returncode == 1 and "synthetic" in r.stdout


@pytest.mark.slow
def test_predict_cli_roundtrip(smoke, tmp_path):
    """The saved model scores a WFDB file; recordings under 2 h are refused."""
    from nidra.data.synthetic import generate_recording, write_apnea_ecg_like

    t, _, _ = smoke
    write_apnea_ecg_like(generate_recording("syn_new", 5, hours=2.2), tmp_path)
    base = [sys.executable, "-m", "nidra.predict", "--model", str(t / "res" / "models" / "final_M2.joblib")]
    ok = subprocess.run(base + ["--wfdb", str(tmp_path / "syn_new"), "--out", str(tmp_path / "o")], cwd=ROOT,
                        capture_output=True, text=True)
    assert ok.returncode == 0 and "NOT a diagnosis" in ok.stdout
    assert json.loads((tmp_path / "o_summary.json").read_text())["status"] in ("ok", "insufficient_signal")
    write_apnea_ecg_like(generate_recording("syn_short", 5, hours=0.5), tmp_path)
    short = subprocess.run(base + ["--wfdb", str(tmp_path / "syn_short")], cwd=ROOT, capture_output=True, text=True)
    assert short.returncode == 2 and "too short" in short.stdout
