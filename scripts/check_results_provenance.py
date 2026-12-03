"""Pre-commit / pre-submission guard.

    python scripts/check_results_provenance.py results demo/data

Fails (exit 1) if any JSON under the given dirs has data_source != "physionet", a missing envelope field,
git_dirty == true, or a config_hash that differs between files of the same run. Prints a table of files.
Run this before committing results and before deploying the demo.

Files without an envelope at all (e.g. ``results/run_log.json`` wrapper, human notes) are reported as
"no envelope" and count as a failure unless they are listed in ``IGNORED``.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REQUIRED = ["schema_version", "nidra_version", "dataset", "data_source", "protocol", "git_commit", "git_dirty",
            "seed", "config_hash", "config_path", "created_utc", "python", "packages"]
IGNORED = {"run_log.json"}  # carries its own envelope copy but is a log, not a result


def _envelope_of(doc: object) -> dict | None:
    """Result files nest the envelope under "envelope"; demo files too (next to their fields)."""
    if isinstance(doc, dict) and isinstance(doc.get("envelope"), dict):
        return doc["envelope"]
    return None


def check_dirs(dirs: list[Path]) -> tuple[list[tuple[str, str, str]], list[str]]:
    """Return (rows of (file, status, config_hash[:8]), list of problem strings)."""
    rows: list[tuple[str, str, str]] = []
    problems: list[str] = []
    hashes: dict[str, set[str]] = {}
    for d in dirs:
        files = sorted(d.rglob("*.json"))
        if not files:
            problems.append(f"{d}: no JSON files found")
        for f in files:
            if f.name in IGNORED:
                continue
            try:
                env = _envelope_of(json.loads(f.read_text(encoding="utf-8")))
            except json.JSONDecodeError as exc:
                rows.append((str(f), f"bad JSON: {exc}", ""))
                problems.append(f"{f}: invalid JSON")
                continue
            if env is None:
                rows.append((str(f), "no envelope", ""))
                problems.append(f"{f}: no envelope")
                continue
            bad = [k for k in REQUIRED if k not in env]
            if bad:
                problems.append(f"{f}: envelope missing {bad}")
            if env.get("data_source") != "physionet":
                problems.append(f"{f}: data_source={env.get('data_source')!r} (must be 'physionet')")
            if env.get("git_dirty") is not False:
                problems.append(f"{f}: git_dirty={env.get('git_dirty')!r} (run from a clean tree)")
            h = str(env.get("config_hash", ""))
            hashes.setdefault(str(d), set()).add(h)
            rows.append((str(f), f"{env.get('data_source')}/dirty={env.get('git_dirty')}", h[:8]))
    all_hashes = set().union(*hashes.values()) if hashes else set()
    if len(all_hashes) > 1:
        problems.append(f"config_hash differs between files: {sorted(h[:8] for h in all_hashes)}")
    return rows, problems


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if not args:
        print(__doc__)
        return 1
    rows, problems = check_dirs([Path(a) for a in args])
    width = max((len(r[0]) for r in rows), default=10)
    for name, status, h in rows:
        print(f"{name:<{width}}  {status:<30} {h}")
    if problems:
        print("\nPROVENANCE CHECK FAILED:")
        for p in problems:
            print(" -", p)
        return 1
    print(f"\nOK: {len(rows)} files, all physionet, clean tree, one config hash.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
