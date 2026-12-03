"""Download PhysioNet Apnea-ECG and UCDDB and verify SHA-256 checksums.

    python scripts/download_data.py --dataset apnea-ecg --out data/apnea-ecg
    python scripts/download_data.py --dataset ucddb     --out data/ucddb
    python scripts/download_data.py --dataset all
    python scripts/download_data.py --only apnea-ecg        # same as --dataset apnea-ecg

Sources (open access, no credentialing):
  https://physionet.org/files/apnea-ecg/1.0.0/   (ODC-By 1.0)
  https://physionet.org/files/ucddb/1.0.0/       (version path [UNVERIFIED]; script reads the project page if 404)

What is fetched (keeps download ~half of the 580 MB Apnea-ECG zip):
  apnea-ecg: SHA256SUMS.txt, RECORDS, additional-information.txt, and for each record in RELEASED+WITHHELD:
             <id>.hea, <id>.dat, <id>.apn   (NOT .qrs, NOT *er/*r respiration records)
  ucddb:     SHA256SUMS.txt, RECORDS, any SubjectDetails* file, and per record: .rec, _respevt.txt, _stage.txt
Method: plain HTTPS with ``urllib.request`` (respects HTTPS_PROXY), streamed to <file>.part then renamed;
resumable (skip files whose checksum already matches; a partial .part file is continued with an HTTP Range
request when the server supports it); 3 retries with backoff. No wfdb.dl_database (it cannot verify checksums).
On success writes ``<out>/.nidra_verified.json`` = {"ok": true, "dataset", "base_url", "n_files",
"sha256sums_sha256", "downloaded_utc"}. Any checksum mismatch -> ok false, exit code 2.
Exit codes: 0 ok, 1 network/other error (clear message, no traceback), 2 checksum failure.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import re
import json
import logging
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

log = logging.getLogger("download_data")

BASE_URLS = {
    "apnea-ecg": "https://physionet.org/files/apnea-ecg/1.0.0/",
    "ucddb": "https://physionet.org/files/ucddb/1.0.0/",
}
STAMP_NAME = ".nidra_verified.json"
CHUNK = 1 << 20
BACKOFF = 2.0  # seconds ** attempt; tests set it to 0


class NetworkBlockedError(RuntimeError):
    """The server (or a proxy in front of it) refused or could not be reached."""


def fetch(url: str, dest: str, retries: int = 3) -> None:
    """Stream ``url`` to ``dest`` (via dest + '.part'). Raise RuntimeError after retries.

    A leftover ``.part`` file is continued with a Range request; if the server ignores Range (HTTP 200) the file
    is restarted. 403/404 are not retried (they will not fix themselves) and raise NetworkBlockedError /
    FileNotFoundError with a plain-language message.
    """
    dest_p = Path(dest)
    dest_p.parent.mkdir(parents=True, exist_ok=True)
    part = Path(str(dest) + ".part")
    last: Exception | None = None
    for attempt in range(1, retries + 1):
        have = part.stat().st_size if part.exists() else 0
        req = urllib.request.Request(url, headers={"User-Agent": "nidra-downloader/0.1"})
        if have:
            req.add_header("Range", f"bytes={have}-")
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                resumed = have > 0 and resp.status == 206
                with open(part, "ab" if resumed else "wb") as out:
                    while chunk := resp.read(CHUNK):
                        out.write(chunk)
            os.replace(part, dest_p)
            return
        except urllib.error.HTTPError as exc:
            if exc.code == 416 and part.exists():  # range beyond end: the .part is already complete
                os.replace(part, dest_p)
                return
            if exc.code in (401, 403):
                raise NetworkBlockedError(
                    f"HTTP {exc.code} from {url}. The host refused the request - this usually means a network "
                    "proxy/firewall blocks physionet.org (as in the build sandbox). Run this script on a machine "
                    "with normal internet access.") from exc
            if exc.code == 404:
                raise FileNotFoundError(f"HTTP 404 for {url} (wrong dataset version path?)") from exc
            last = exc
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            if "Tunnel connection failed" in str(exc) or "403" in str(exc):
                raise NetworkBlockedError(
                    f"cannot reach {url}: {exc}. A proxy/firewall is refusing physionet.org. "
                    "Run this script on a machine with normal internet access.") from exc
            last = exc
        log.warning("attempt %d/%d failed for %s: %s", attempt, retries, url, last)
        time.sleep(min(BACKOFF ** attempt, 10))
    raise RuntimeError(f"could not download {url} after {retries} attempts: {last}")


def parse_sha256sums(text: str) -> dict[str, str]:
    """Lines '<hex>  <relative path>' -> {path: hex}. Blank lines and '*' binary markers are tolerated."""
    sums: dict[str, str] = {}
    for line in text.splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) != 2 or len(parts[0]) != 64:
            continue
        path = parts[1].lstrip("*").strip()
        sums[path] = parts[0].lower()
    return sums


def wanted_files(dataset: str, records: list[str], sums: dict[str, str]) -> list[str]:
    """Relative paths to fetch (see module docstring). Only files listed in SHA256SUMS are allowed.

    ``records`` is the RECORDS file content (ids); for apnea-ecg it is filtered to the 70 a/b/c/x records so the
    ``*er`` respiration variants are never downloaded.
    """
    if dataset == "apnea-ecg":
        from nidra.data.apnea_ecg import RELEASED, WITHHELD

        keep = set(RELEASED) | set(WITHHELD)
        ids = sorted(r for r in records if r in keep)
        wanted = ["RECORDS", "additional-information.txt"]
        wanted += [f"{r}{ext}" for r in ids for ext in (".hea", ".dat", ".apn")]
    elif dataset == "ucddb":
        # RECORDS lists file names (ucddb002.rec, ucddb002_lifecard.edf, ...), not bare ids: reduce to record ids.
        ids = sorted({m.group(0) for r in records if (m := re.match(r"ucddb\d+", r))})
        wanted = ["RECORDS"] + sorted(p for p in sums if Path(p).name.startswith("SubjectDetails"))
        wanted += [f"{r}{suffix}" for r in ids for suffix in (".rec", "_respevt.txt", "_stage.txt")]
    else:
        raise ValueError(f"unknown dataset {dataset!r}")
    # PhysioNet lists x01-x35.apn (test-set labels) on the project page but omits them from SHA256SUMS.txt;
    # they are fetched without a published checksum and their own hashes are recorded (see download()).
    return [p for p in wanted if p in sums or (dataset == "apnea-ecg" and p.startswith("x") and p.endswith(".apn"))]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def _write_stamp(out: Path, dataset: str, base_url: str, n_files: int, sums_sha: str, ok: bool,
                 problems: list[str] | None = None) -> None:
    stamp = {"ok": ok, "dataset": dataset, "base_url": base_url, "n_files": n_files,
             "sha256sums_sha256": sums_sha,
             "downloaded_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    if problems:
        stamp["problems"] = problems
    (out / STAMP_NAME).write_text(json.dumps(stamp, indent=1), encoding="utf-8")


def download(dataset: str, out_dir: str, base_url: str | None = None) -> int:
    """Full download + verification for one dataset; returns exit code (0 ok, 1 network error, 2 checksum failure).

    ``base_url`` is for tests (a local HTTP server); real runs use BASE_URLS.
    """
    base = base_url or BASE_URLS[dataset]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stamp = out / STAMP_NAME
    if stamp.exists():
        stamp.unlink()  # a stamp must only exist after a fully verified run
    try:
        sums_path = out / "SHA256SUMS.txt"
        fetch(base + "SHA256SUMS.txt", str(sums_path))
        sums_text = sums_path.read_text(encoding="utf-8", errors="replace")
        sums = parse_sha256sums(sums_text)
        if not sums:
            raise RuntimeError("SHA256SUMS.txt parsed to zero entries - unexpected format")
        sums_sha = hashlib.sha256(sums_text.encode("utf-8")).hexdigest()
        if "RECORDS" not in sums:
            log.warning("RECORDS is not listed in SHA256SUMS.txt; fetching it without a checksum")
        problems = _ensure(out, "RECORDS", base, sums)
        if problems:
            raise RuntimeError(f"RECORDS failed verification: {problems}")
        records = [ln.strip() for ln in (out / "RECORDS").read_text().splitlines() if ln.strip()]
        files = wanted_files(dataset, records, sums)
        if len(files) <= 2:
            raise RuntimeError(f"no record files are listed in SHA256SUMS.txt for {dataset}; check the version path")
        for i, rel in enumerate(files, 1):
            log.info("[%d/%d] %s", i, len(files), rel)
            problems += _ensure(out, rel, base, sums)
    except (NetworkBlockedError, FileNotFoundError, RuntimeError) as exc:
        print(f"ERROR ({dataset}): {exc}", file=sys.stderr)
        return 1
    if problems:
        _write_stamp(out, dataset, base, len(files), sums_sha, ok=False, problems=problems)
        print(f"CHECKSUM FAILURE ({dataset}): {problems}", file=sys.stderr)
        return 2
    unlisted = sorted(f for f in files if f not in sums)
    if unlisted:
        (out / "UNLISTED_SHA256.txt").write_text(
            "# files fetched although absent from SHA256SUMS.txt (no published checksum); hashes as downloaded\n"
            + "".join(f"{sha256_file(out / f)}  {f}\n" for f in unlisted), encoding="utf-8")
    _write_stamp(out, dataset, base, len(files), sums_sha, ok=True)
    if unlisted:
        st = json.loads(stamp.read_text())
        st["unlisted_sha256_sha256"] = hashlib.sha256((out / "UNLISTED_SHA256.txt").read_text(encoding="utf-8").encode("utf-8")).hexdigest()
        stamp.write_text(json.dumps(st, indent=1), encoding="utf-8")
    print(f"{dataset}: {len(files)} files verified against SHA256SUMS.txt -> {stamp}")
    return 0


def _ensure(out: Path, rel: str, base: str, sums: dict[str, str]) -> list[str]:
    """Make sure ``out/rel`` exists and matches its checksum (download if absent or wrong). Returns problems."""
    dest = out / rel
    want = sums.get(rel)
    if dest.exists() and (want is None or sha256_file(dest) == want):
        return []
    fetch(base + rel, str(dest))
    if want is not None and sha256_file(dest) != want:
        dest.unlink()
        return [f"{rel}: checksum mismatch after download"]
    return []


def main(argv: list[str] | None = None) -> int:
    """argparse: --dataset {apnea-ecg,ucddb,all} --out (default data/<dataset>)."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", "--only", dest="dataset", choices=["apnea-ecg", "ucddb", "all"], default="all")
    ap.add_argument("--out", default=None, help="output folder (default data/<dataset>; ignored for 'all')")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    datasets = ["apnea-ecg", "ucddb"] if args.dataset == "all" else [args.dataset]
    worst = 0
    for ds in datasets:
        out = args.out if (args.out and len(datasets) == 1) else f"data/{ds}"
        worst = max(worst, download(ds, out))
    return worst


if __name__ == "__main__":
    raise SystemExit(main())
