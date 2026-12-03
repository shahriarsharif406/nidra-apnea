"""Single-command reproduction.

    python -m nidra.run_all --config configs/default.yaml           # real PhysioNet data (after download)
    python -m nidra.run_all --config configs/smoke.yaml             # synthetic smoke test, ~2 min, NO results

Stages (in order; --stages to run a subset, e.g. --stages features,leakage):
  verify   -> data present + checksum stamp (physionet) / generate (synthetic); results/data_verification.json
  features -> cache/features_*.csv.gz for apnea-ecg and ucddb
  subjects -> results/apnea_ecg_subject_groups.json
  leakage  -> results/leakage.json, results/oof_apnea_ecg_*.csv.gz
  models   -> results/h1_models.json
  external -> results/external_ucddb.json, results/external_ucddb_per_record.csv, results/models/final_M2.joblib
  failures -> results/failures.json
  figures  -> results/figures/*.png|svg
  report   -> results/REPORT.md (exit code 3 if synthetic)
  demo     -> demo/data/*.json (skipped for synthetic unless --allow-synthetic-demo)
Also writes results/run_log.json: stage timings, envelope, argv.
"""
from __future__ import annotations

import argparse
import json
import logging
import random
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from nidra.config import load_config
from nidra.provenance import make_envelope, nan_to_none, read_result, write_result

log = logging.getLogger("nidra.run_all")
STAGES = ["verify", "features", "subjects", "leakage", "models", "external", "failures", "figures", "report", "demo"]
EXIT_OK, EXIT_ERROR, EXIT_SYNTHETIC, EXIT_NO_DATA = 0, 1, 3, 4


class Context:
    """Everything a stage needs; tables are loaded lazily from the cache so any stage can run alone."""

    def __init__(self, cfg: dict[str, Any], allow_synthetic_demo: bool) -> None:
        self.cfg = cfg
        self.results = Path(cfg["paths"]["results_dir"])
        self.cache = Path(cfg["data"]["cache_dir"])
        self.allow_synthetic_demo = allow_synthetic_demo
        self._tables: dict[str, tuple[pd.DataFrame, dict]] = {}

    def table(self, dataset: str) -> tuple[pd.DataFrame, dict]:
        from nidra.features.build import build_dataset_table

        if dataset not in self._tables:
            self._tables[dataset] = build_dataset_table(dataset, self.cfg, self.cache)
        return self._tables[dataset]

    def groups(self) -> dict[str, str]:
        _, payload = read_result(self.results / "apnea_ecg_subject_groups.json")
        return payload["groups"]

    def grouped_apnea(self) -> pd.DataFrame:
        from nidra.experiments.common import attach_groups

        return attach_groups(self.table("apnea-ecg")[0], self.groups())


def stage_verify(ctx: Context) -> int:
    """Real data: run U1-U7 (results/data_verification.json) and stop if a UCDDB parsing fact (U4-U6) failed.
    Synthetic data: generate the files (so the real loaders are exercised) and write the same file, all
    'not_checkable'."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from verify_data import write_verification

    from nidra.data.registry import DATASET_KEYS, iter_recordings

    if ctx.cfg["data"]["source"] == "synthetic":
        for ds in DATASET_KEYS:
            next(iter_recordings(ds, ctx.cfg, limit=1))
    checks = write_verification(ctx.cfg, ctx.results)
    failed = [c["id"] for c in checks if c["status"] == "failed"]
    if failed:
        log.warning("data verification FAILED for %s - see results/data_verification.json", failed)
    if set(failed) & {"U4", "U5", "U6"}:
        log.error("UCDDB parsing assumptions do not hold; fix the parser and EVAL_PROTOCOL Deviations first")
        return EXIT_ERROR
    return EXIT_OK


def stage_features(ctx: Context) -> int:
    for ds in ("apnea-ecg", "ucddb"):
        df, _ = ctx.table(ds)
        log.info("%s feature table: %d minutes, %d records", ds, len(df), df["record_id"].nunique())
    return EXIT_OK


def stage_subjects(ctx: Context) -> int:
    from nidra.data.subjects import LITERATURE_GROUPS, derive_subject_groups, template_similarity
    from nidra.features.build import info_from_meta

    df, metas = ctx.table("apnea-ecg")
    ids = sorted(df["record_id"].unique())
    templates = {r: np.array(metas[r]["template"]) for r in ids}
    mode = ctx.cfg["subjects"]["mode"]
    groups, evidence = derive_subject_groups(ids, info_from_meta(metas), templates, ctx.cfg, mode)
    sizes = pd.Series(groups).value_counts()
    pair_r = [template_similarity(templates[a], templates[b]) for i, a in enumerate(ids) for b in ids[i + 1:]]
    diagnostics = {
        "n_records": len(ids), "n_groups": int(sizes.size), "largest_group_size": int(sizes.max()),
        "merges_by_rule": pd.Series([e["rule"] for e in evidence]).value_counts().to_dict() if evidence else {},
        "pairwise_template_r_percentiles": dict(zip(["p5", "p25", "p50", "p75", "p95"],
                                                    np.percentile(pair_r, [5, 25, 50, 75, 95]).tolist())),
        "literature_groups_present": [sorted(g & set(ids)) for g in LITERATURE_GROUPS],
    }
    if sizes.max() > 0.3 * len(ids):
        log.warning("subject grouping merged %d of %d records into one group; the template rule may over-merge "
                    "(see pairwise_template_r_percentiles in apnea_ecg_subject_groups.json)", sizes.max(), len(ids))
    payload = {"groups": groups, "evidence": evidence, "mode": mode, "n_groups": int(sizes.size),
               "diagnostics": diagnostics}
    write_result(ctx.results / "apnea_ecg_subject_groups.json", nan_to_none(payload),
                 make_envelope(ctx.cfg, "apnea-ecg", df["data_source"].iloc[0]))
    return EXIT_OK


def stage_leakage(ctx: Context) -> int:
    from nidra.experiments.leakage import run_leakage_study

    run_leakage_study(ctx.grouped_apnea(), ctx.cfg, ctx.results)
    return EXIT_OK


def stage_models(ctx: Context) -> int:
    from nidra.experiments.leakage import run_model_comparison

    run_model_comparison(ctx.grouped_apnea(), ctx.cfg, ctx.results)
    return EXIT_OK


def stage_external(ctx: Context) -> int:
    from nidra.experiments.external import run_external, ucddb_references
    from nidra.features.build import info_from_meta

    df_a, metas = ctx.table("apnea-ecg")
    df_u, _ = ctx.table("ucddb")
    refs = ucddb_references(ctx.cfg, ctx.cache)
    run_external(ctx.grouped_apnea(), df_u, refs, info_from_meta(metas), ctx.cfg, ctx.results)
    return EXIT_OK


def stage_failures(ctx: Context) -> int:
    from nidra.eval.failures import FAILURE_CODES, find_failures, merge_failure_notes

    q = ctx.cfg["quality"]["record_max_abstain_fraction"]
    env_l, leak = read_result(ctx.results / "leakage.json")
    env_e, ext = read_result(ctx.results / "external_ucddb.json")
    h1 = pd.DataFrame(leak["protocols"]["H1"]["per_record"])
    h1 = h1.assign(dataset="apnea-ecg", protocol="H1", ahi_ref=np.nan, ahi_hat=np.nan,
                   status=np.where(1 - h1["coverage"] > q, "insufficient_signal", "ok"))
    e1 = pd.DataFrame(ext["per_record"])
    cols = ["dataset", "record_id", "protocol", "ahi_ref", "ahi_hat", "coverage", "status", "minute_accuracy"]
    per_record = pd.concat([h1[cols], e1[cols]], ignore_index=True)
    cases = merge_failure_notes(find_failures(per_record, ctx.cfg), ctx.results / "failure_notes.yaml")
    write_result(ctx.results / "failures.json", nan_to_none({"codes": FAILURE_CODES, "cases": cases}),
                 make_envelope(ctx.cfg, ["apnea-ecg", "ucddb"], env_e["data_source"]))
    n_fr = sum(1 for c in cases if c["direction"] == "false_reassurance")
    log.info("%d failure cases (%d false reassurance)", len(cases), n_fr)
    return EXIT_OK


def stage_figures(ctx: Context) -> int:
    from nidra.report.figures import make_all_figures

    make_all_figures(ctx.results)
    return EXIT_OK


def stage_report(ctx: Context) -> int:
    from nidra.report.report import write_report

    return write_report(ctx.results)


def stage_demo(ctx: Context) -> int:
    from nidra.export.demo_json import export_demo
    from nidra.provenance import SyntheticDataError

    try:
        written = export_demo(ctx.results, ctx.cfg["demo"]["out_dir"], ctx.cfg,
                              allow_synthetic=ctx.allow_synthetic_demo)
    except SyntheticDataError:
        log.warning("demo export skipped: results are synthetic (use --allow-synthetic-demo for UI development)")
        return EXIT_OK
    log.info("demo export: %d files -> %s", len(written), ctx.cfg["demo"]["out_dir"])
    return EXIT_OK


STAGE_FUNCS = {"verify": stage_verify, "features": stage_features, "subjects": stage_subjects,
               "leakage": stage_leakage, "models": stage_models, "external": stage_external,
               "failures": stage_failures, "figures": stage_figures, "report": stage_report, "demo": stage_demo}


def _setup_logging(results_dir: Path) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    handlers = [logging.StreamHandler(sys.stdout), logging.FileHandler(results_dir / "run.log", mode="w", encoding="utf-8")]
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", handlers=handlers, force=True)


def main(argv: list[str] | None = None) -> int:
    """argparse: --config (required), --stages (comma list, default all), --set key=value (repeatable,
    passed to load_config overrides), --allow-synthetic-demo. Seeds numpy global RNG and Python random from
    cfg["seed"] (components still take explicit seeds). Logs to stdout and results/run.log. Returns exit code.

    Exit codes: 0 ok, 1 error, 3 synthetic run (report refuses headline numbers), 4 PhysioNet data not available.
    """
    ap = argparse.ArgumentParser(description="Run the Nidra pipeline end to end")
    ap.add_argument("--config", required=True)
    ap.add_argument("--stages", default=",".join(STAGES), help=f"comma list from: {', '.join(STAGES)}")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="dotted config override")
    ap.add_argument("--allow-synthetic-demo", action="store_true", help="UI development only; watermarked output")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    unknown = [s for s in stages if s not in STAGE_FUNCS]
    if unknown:
        ap.error(f"unknown stage(s) {unknown}; choose from {STAGES}")
    ctx = Context(cfg, args.allow_synthetic_demo)
    _setup_logging(ctx.results)
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    from nidra.data.registry import DataNotAvailableError

    timings: dict[str, float] = {}
    exit_code = EXIT_OK
    for stage in stages:
        log.info("=== stage: %s", stage)
        t0 = time.time()
        try:
            rc = STAGE_FUNCS[stage](ctx)
        except DataNotAvailableError as exc:
            log.error("%s", exc)
            return EXIT_NO_DATA
        except Exception:  # noqa: BLE001 - report the failing stage, keep the log
            log.error("stage %s failed:\n%s", stage, traceback.format_exc())
            return EXIT_ERROR
        timings[stage] = round(time.time() - t0, 2)
        log.info("stage %s finished in %.1f s (rc=%d)", stage, timings[stage], rc)
        if rc == EXIT_ERROR:
            return EXIT_ERROR
        exit_code = max(exit_code, rc)
    source = ctx._tables["apnea-ecg"][0]["data_source"].iloc[0] if "apnea-ecg" in ctx._tables else cfg["data"]["source"]
    write_result(ctx.results / "run_log.json",
                 {"argv": sys.argv if argv is None else list(argv), "stages": stages, "timings_s": timings,
                  "total_s": round(sum(timings.values()), 2), "exit_code": exit_code},
                 make_envelope(cfg, ["apnea-ecg", "ucddb"], source))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
