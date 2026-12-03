"""Loaders round-trip through synthetic files written in the assumed on-disk formats; download-script helpers."""
import ast
import datetime as dt
import functools
import hashlib
import http.server
import importlib.util
import threading
from pathlib import Path

import numpy as np
import pytest

from conftest import ROOT, physionet_available


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_synthetic_is_deterministic(syn_apnea_record):
    """Same seed -> identical ecg bytes and labels; different seed -> different."""
    from nidra.data.synthetic import generate_recording

    again = generate_recording("syn_a01", seed=1, hours=0.5, style="apnea-ecg")
    assert again.ecg.tobytes() == syn_apnea_record.ecg.tobytes()
    assert np.array_equal(again.minute_labels, syn_apnea_record.minute_labels)
    other = generate_recording("syn_a01", seed=2, hours=0.5, style="apnea-ecg")
    assert other.ecg.tobytes() != syn_apnea_record.ecg.tobytes()


def test_synthetic_always_labelled_synthetic(syn_apnea_record, syn_ucddb_record):
    """data_source == "synthetic"; nidra/data/synthetic.py source never contains the string '.nidra_verified'
    except in the guard docstring (grep test)."""
    assert syn_apnea_record.data_source == syn_ucddb_record.data_source == "synthetic"
    src = (ROOT / "nidra" / "data" / "synthetic.py").read_text()
    tree = ast.parse(src)
    guard = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "write_verified_stamp_is_forbidden")
    guard_doc = ast.get_docstring(guard, clean=False)
    assert ".nidra_verified" in guard_doc
    assert ".nidra_verified" not in src.replace(guard_doc, "")


def test_apnea_ecg_roundtrip(tmp_path, syn_apnea_record):
    """write_apnea_ecg_like -> apnea_ecg.load_record: fs 100, ecg allclose (fmt16 quantisation tol),
    minute_labels identical."""
    from nidra.data import apnea_ecg
    from nidra.data.synthetic import write_apnea_ecg_like

    write_apnea_ecg_like(syn_apnea_record, tmp_path)
    back = apnea_ecg.load_record(tmp_path, "syn_a01", "synthetic")
    assert back.fs == 100.0 and len(back.ecg) == len(syn_apnea_record.ecg)
    assert np.allclose(back.ecg, syn_apnea_record.ecg, atol=0.0051)  # 1/200 mV per digital step
    assert np.array_equal(back.minute_labels, syn_apnea_record.minute_labels)
    assert back.data_source == "synthetic"
    info = apnea_ecg.load_additional_info(tmp_path)
    assert info.loc["syn_a01", "sex"] in ("M", "F") and info.loc["syn_a01", "age"] == syn_apnea_record.meta["age"]


def test_ucddb_roundtrip(tmp_path, syn_ucddb_record):
    """write_ucddb_like -> ucddb.load_record: fs 128, events (onset within 1 s, kinds equal), stages equal,
    start_time equal; midnight-wrap case: start 23:50:00, event at 00:05:00 -> onset 900 s."""
    from nidra.data import ucddb
    from nidra.data.synthetic import write_ucddb_like

    write_ucddb_like(syn_ucddb_record, tmp_path)
    assert ucddb.list_records(tmp_path) == ["syn_ucddb002"]
    back = ucddb.load_record(tmp_path, "syn_ucddb002", "synthetic")
    assert back.fs == 128.0 and back.start_time == syn_ucddb_record.start_time
    assert np.allclose(back.ecg, syn_ucddb_record.ecg, atol=0.001)  # uV int16 over +-5 mV
    assert len(back.events) == len(syn_ucddb_record.events)
    for a, b in zip(back.events, syn_ucddb_record.events):
        assert abs(a.onset_s - b.onset_s) <= 1.0 and a.kind == b.kind
    assert np.array_equal(back.stages, syn_ucddb_record.stages)
    assert back.meta["ecg_channel_label"] == "ECG"

    f = tmp_path / "wrap_respevt.txt"
    f.write_text("Time Type Duration\n00:05:00  APNEA-O  20\n23:55:10  HYP-O  12\n")
    evs = ucddb.parse_respevt(f, dt.datetime(2000, 1, 1, 23, 50, 0))
    assert [e.onset_s for e in evs] == [310.0, 900.0]


def test_ucddb_unknown_event_type_maps_to_other(tmp_path):
    """A line with type 'PB' -> kind 'other', counts_for_ahi False, counted in the unknown-type counter."""
    from nidra.data import ucddb

    ucddb.UNKNOWN_EVENT_TYPES.clear()
    f = tmp_path / "x_respevt.txt"
    f.write_text("22:10:00  PB  45\n22:11:00  APNEA-O  15\n")
    evs = ucddb.parse_respevt(f, dt.datetime(2000, 1, 1, 22, 0, 0))
    assert evs[0].kind == "other" and not evs[0].counts_for_ahi and evs[0].raw_type == "PB"
    assert evs[1].counts_for_ahi
    assert ucddb.UNKNOWN_EVENT_TYPES["PB"] == 1
    with pytest.raises(ValueError):
        (tmp_path / "empty.txt").write_text("header only\n")
        ucddb.parse_respevt(tmp_path / "empty.txt", dt.datetime(2000, 1, 1))


def test_registry_refuses_unverified_physionet(tmp_path, smoke_cfg):
    """cfg data.source=physionet with a root lacking .nidra_verified.json -> DataNotAvailableError whose
    message contains 'scripts/download_data.py'."""
    from nidra.data.registry import DataNotAvailableError, iter_recordings

    smoke_cfg["data"]["source"] = "physionet"
    smoke_cfg["data"]["apnea_ecg_root"] = str(tmp_path / "nothing")
    with pytest.raises(DataNotAvailableError, match="scripts/download_data.py"):
        next(iter_recordings("apnea-ecg", smoke_cfg))


def test_registry_never_writes_synthetic_into_verified_root(tmp_path, smoke_cfg):
    """A verified-stamped folder is protected from synthetic writes (no path labels synthetic data physionet)."""
    from nidra.data.registry import iter_recordings

    (tmp_path / ".nidra_verified.json").write_text('{"ok": true}')
    smoke_cfg["data"]["apnea_ecg_root"] = str(tmp_path)
    with pytest.raises(RuntimeError, match="refusing"):
        next(iter_recordings("apnea-ecg", smoke_cfg))


def test_registry_synthetic_pairs_share_person(tmp_path, smoke_cfg):
    """repeat_subject_pairs get identical demographics; every record is labelled synthetic."""
    from nidra.data.registry import iter_recordings

    smoke_cfg["data"]["apnea_ecg_root"] = str(tmp_path / "ae")
    recs = {r.record_id: r for r in iter_recordings("apnea-ecg", smoke_cfg, limit=8)}
    assert {r.data_source for r in recs.values()} == {"synthetic"}
    for k in ("age", "sex", "height_cm", "weight_kg"):
        assert recs["a01"].meta[k] == recs["x01"].meta[k] if "x01" in recs else True
    assert recs["a01"].meta["split"] == "released"


# ---------- download script helpers (no network) ----------

SUMS = """\
{h1}  RECORDS
{h1}  additional-information.txt
{h1}  a01.hea
{h1}  a01.dat
{h1}  a01.apn
{h1}  a01.qrs
{h1}  a01er.hea
{h1}  x35.hea
{h1}  x35.dat
{h1}  x35.apn
""".format(h1="a" * 64)


def test_parse_sha256sums_and_wanted_files_apnea():
    dl = _load_script("download_data")
    sums = dl.parse_sha256sums(SUMS + "\nnot a checksum line\n" + "b" * 64 + " *star.txt\n")
    assert sums["a01.hea"] == "a" * 64 and sums["star.txt"] == "b" * 64 and len(sums) == 11
    files = dl.wanted_files("apnea-ecg", ["a01", "a01er", "x35", "x36"], sums)
    assert "a01.qrs" not in files and "a01er.hea" not in files          # not requested
    assert {"a01.hea", "a01.dat", "a01.apn", "x35.apn", "RECORDS"} <= set(files)
    assert all(f in sums for f in files)                                 # only checksum-listed files


def test_wanted_files_ucddb():
    dl = _load_script("download_data")
    sums = {p: "c" * 64 for p in ["RECORDS", "SubjectDetails.xls", "ucddb002.rec", "ucddb002_respevt.txt",
                                  "ucddb002_stage.txt", "ucddb002_lifecard.edf", "ucddb003.rec"]}
    files = dl.wanted_files("ucddb", ["ucddb002", "ucddb003"], sums)
    assert "SubjectDetails.xls" in files and "ucddb002_lifecard.edf" not in files
    assert "ucddb003.rec" in files and "ucddb003_stage.txt" not in files  # absent from sums -> not fetched


def _serve(directory: Path):
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(directory))
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def test_download_against_local_server_verifies_resumes_and_detects_corruption(tmp_path, monkeypatch):
    """End-to-end with a localhost HTTP server: stamp written only when all checksums match; a corrupted file
    gives exit code 2 and ok=false; a blocked/unreachable host gives exit code 1 (no traceback)."""
    import json

    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    dl = _load_script("download_data")
    dl.BACKOFF = 0.0
    site = tmp_path / "site"
    site.mkdir()
    files = {"RECORDS": b"a01\nx35\n", "additional-information.txt": b"hello",
             "a01.hea": b"h1", "a01.dat": b"d" * 5000, "a01.apn": b"p", "x35.hea": b"h2",
             "x35.dat": b"e" * 3000, "x35.apn": b"q"}
    for name, blob in files.items():
        (site / name).write_bytes(blob)
    (site / "SHA256SUMS.txt").write_text("".join(f"{hashlib.sha256(b).hexdigest()}  {n}\n" for n, b in files.items()))
    srv = _serve(site)
    base = f"http://127.0.0.1:{srv.server_address[1]}/"
    out = tmp_path / "out"
    try:
        (out).mkdir()
        (out / "a01.dat.part").write_bytes(b"d" * 1000)             # partial file -> Range resume
        assert dl.download("apnea-ecg", str(out), base_url=base) == 0
        stamp = json.loads((out / ".nidra_verified.json").read_text())
        assert stamp["ok"] is True and stamp["n_files"] == 8
        assert (out / "a01.dat").read_bytes() == files["a01.dat"]
        # corrupt a file on the server side: checksum list no longer matches
        (site / "x35.dat").write_bytes(b"corrupt")
        (out / "x35.dat").unlink()
        assert dl.download("apnea-ecg", str(out), base_url=base) == 2
        assert json.loads((out / ".nidra_verified.json").read_text())["ok"] is False
    finally:
        srv.shutdown()
        srv.server_close()
    assert dl.download("apnea-ecg", str(tmp_path / "out2"), base_url=base) == 1  # server gone


@pytest.mark.physionet
@pytest.mark.skipif(not physionet_available(), reason="PhysioNet data not downloaded")
def test_real_apnea_ecg_a01_basic():
    """a01: fs 100, ~8-9 h, minute_labels mostly 1 (a = apnea group). Prints facts for data_verification."""
    from nidra.data import apnea_ecg

    rec = apnea_ecg.load_record(ROOT / "data" / "apnea-ecg", "a01", "physionet")
    hours = len(rec.ecg) / rec.fs / 3600
    print(f"a01: fs={rec.fs} hours={hours:.2f} apnea_fraction={np.mean(rec.minute_labels == 1):.2f}")
    assert rec.fs == 100.0 and 6 < hours < 11
    assert np.mean(rec.minute_labels == 1) > 0.5


def test_verify_data_reports_pass_and_fail_per_fact(tmp_path, smoke_cfg):
    """verify_data logic on synthetic files in tmp folders carrying a test-only stamp: U2/U4/U5/U6 hold, U1/U3
    fail (not 70 / 25 records), and the CLI exits 1. (The stamp is fabricated here only to exercise the code.)"""
    from conftest import write_test_stamp
    from nidra.data import registry
    from nidra.data.verify import run_verification

    smoke_cfg["data"]["apnea_ecg_root"] = str(tmp_path / "ae")
    smoke_cfg["data"]["ucddb_root"] = str(tmp_path / "uc")
    for ds in ("apnea-ecg", "ucddb"):
        next(registry.iter_recordings(ds, smoke_cfg, limit=1))
        write_test_stamp(tmp_path / ("ae" if ds == "apnea-ecg" else "uc"))  # review: a bare {"ok": true} no longer verifies
    got = {c["id"]: c["status"] for c in run_verification(smoke_cfg)}
    assert got["U2"] == "held" and got["U4"] == "held"
    assert got["U1"] == "failed" and got["U3"] == "failed"
    assert got["U5"] == "held" and got["U6"] == "held" and got["U7"] == "failed"  # x07/a05.. absent in synthetic
    unstamped = run_verification({**smoke_cfg, "data": {**smoke_cfg["data"], "ucddb_root": str(tmp_path / "none")}})
    assert {c["status"] for c in unstamped if c["id"] in ("U3", "U4")} == {"not_checkable"}
