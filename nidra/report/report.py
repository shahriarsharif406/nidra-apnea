"""results/REPORT.md generator — the text the README Evaluation section is copied from.

Hard rule: calls provenance.assert_headline_allowed on EVERY result file it reads. If any file is synthetic,
the report is still written (so the smoke test exercises it) but every number is replaced by "—", the title
becomes "SYNTHETIC SMOKE RUN — NO RESULTS", and the function returns exit code 3.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from nidra.provenance import SyntheticDataError, assert_headline_allowed, read_result

EXIT_NO_RESULTS, EXIT_SYNTHETIC = 2, 3
FILES = ["data_verification.json", "apnea_ecg_subject_groups.json", "leakage.json", "h1_models.json",
         "external_ucddb.json", "failures.json"]
PROTOCOL_NAMES = {"L1": ("L1 random minutes", "yes"), "L2": ("L2 official split", "yes (shared subjects)"),
                  "H1": ("H1 subject-grouped", "no"), "H1_record": ("H1 record-level groups (sensitivity)", "partly")}


class Fmt:
    """Number formatting; with ``hidden`` every number becomes a dash so synthetic output can carry no result."""

    def __init__(self, hidden: bool) -> None:
        self.hidden = hidden

    def num(self, x: Any, nd: int = 2) -> str:
        if self.hidden:
            return "—"
        return "n/a" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{nd}f}"

    def ci(self, d: dict[str, Any] | None, nd: int = 2, unit: str = "") -> str:
        if self.hidden:
            return "—"
        if not d or d.get("point") is None:
            return "n/a"
        u = f" {unit}" if unit else ""
        return f"{self.num(d['point'], nd)} ({self.num(d.get('lo'), nd)}–{self.num(d.get('hi'), nd)}){u}"

    def count(self, x: Any) -> str:
        return "—" if self.hidden else str(int(x))


def _load(results_dir: Path) -> tuple[dict[str, tuple[dict, dict]], bool]:
    """Read every result file present; return ({name: (envelope, payload)}, any_synthetic). The guard is
    called on each envelope before its numbers are allowed into the text."""
    data, synthetic = {}, False
    for name in FILES:
        path = results_dir / name
        if not path.exists():
            continue
        env, payload = read_result(path)
        try:
            assert_headline_allowed(env)
        except SyntheticDataError:
            synthetic = True
        data[name] = (env, payload)
    return data, synthetic


def _leakage_section(f: Fmt, leak: dict[str, Any]) -> list[str]:
    lines = ["## 1. Leaky vs honest evaluation (Apnea-ECG, per-minute labels)", "",
             f"{f.count(leak['n_records'])} records, {f.count(leak['n_minutes'])} labelled minutes, "
             f"{f.count(leak['n_subject_groups'])} derived subject groups. Metrics on non-abstained minutes; 95% "
             "cluster-bootstrap CIs (clusters = subject groups).", "",
             "| Protocol | Leaks people? | AUROC | Accuracy | Sensitivity | Specificity | Accuracy, abstained = negative |",
             "|---|---|---|---|---|---|---|"]
    for pid, (name, leaks) in PROTOCOL_NAMES.items():
        prot = leak["protocols"].get(pid)
        if not prot:
            continue
        m, m2 = prot["metrics"]["exclude"], prot["metrics"]["as_negative"]
        lines.append(f"| {name} | {leaks} | {f.ci(m['auroc'])} | {f.ci(m['accuracy'])} | {f.ci(m['sensitivity'])} | "
                     f"{f.ci(m['specificity'])} | {f.ci(m2['accuracy'])} |")
    if leak["gaps"]:
        lines += ["", "| Gap (paired bootstrap) | AUROC | Accuracy | Sensitivity | Specificity |", "|---|---|---|---|---|"]
        for gid, gap in leak["gaps"].items():
            lines.append(f"| {gid} | " + " | ".join(f.ci(gap[k]) for k in ("auroc", "accuracy", "sensitivity", "specificity")) + " |")
    for d in leak.get("deviations", []):
        lines += ["", f"Deviation: {d}"]
    return lines + [""]


def _models_section(f: Fmt, models: dict[str, Any]) -> list[str]:
    lines = ["## 2. Model comparison under H1 (subject-independent)", "",
             "| Model | AUROC | Accuracy | Sensitivity | Specificity | ECE | AUROC gap vs B1 |", "|---|---|---|---|---|---|---|"]
    for mid, summ in models["models"].items():
        m = summ["metrics"]["exclude"]
        gap = models["gaps_vs_B1"].get(mid)
        lines.append(f"| {mid} | {f.ci(m['auroc'])} | {f.ci(m['accuracy'])} | {f.ci(m['sensitivity'])} | "
                     f"{f.ci(m['specificity'])} | {f.ci(m['ece'], 3)} | {f.ci(gap) if gap else '—'} |")
    return lines + ["", "B0 = prior, B1 = classical CVHR rule, M1 = logistic regression, M2 = LightGBM (primary).", ""]


def _external_section(f: Fmt, ext: dict[str, Any]) -> list[str]:
    mp = ext["mapping"]
    lines = ["## 3. External validation: UCDDB (different hospital and country), AHI in events/h", "",
             f"{f.count(ext['n_scored'])} records scored, {f.count(ext['n_insufficient'])} excluded for insufficient "
             f"signal (listed under Failures). AMI→AHI mapping: AHI = {f.num(mp['a'], 3)} × AMI + {f.num(mp['b'], 2)} "
             f"(source: {mp['source']}).", ""]
    if "mae" not in ext:
        return lines + ["Too few scored records for record-level statistics.", ""]
    ba, sev, s15 = ext["bland_altman"], ext["severity"], ext["screen15"]
    lines += ["| Quantity | Value (95% CI) |", "|---|---|",
              f"| **MAE of AHI (primary endpoint)** | {f.ci(ext['mae'], 1, 'events/h')} |",
              f"| MAE, recalibrated leave-one-out (secondary) | {f.ci(ext.get('mae_recal'), 1, 'events/h')} |",
              f"| Bland-Altman bias (estimate − reference) | {f.ci(ba['bias'], 1, 'events/h')} |",
              f"| Limits of agreement | {f.num(ba['loa_lo'], 1)} to {f.num(ba['loa_hi'], 1)} events/h |",
              f"| Proportional-bias slope | {f.num(ba['prop_bias_slope'], 2)} (p = {f.num(ba['prop_bias_p'], 3)}) |",
              f"| Sensitivity, AHI ≥ 15 | {f.ci(s15['sensitivity'])} |",
              f"| Specificity, AHI ≥ 15 | {f.ci(s15['specificity'])} |",
              f"| Severity agreement, linear-weighted κ | {f.ci(sev['kappa_linear'])} |",
              f"| Exact severity-class agreement | {f.num(sev['exact_agreement'])} |", ""]
    lines += ["Severity confusion (rows = reference, columns = estimate; normal / mild / moderate / severe):", "",
              "| Reference \\ Estimate | normal | mild | moderate | severe |", "|---|---|---|---|---|"]
    for name, row in zip(sev["labels"], sev["confusion"]):
        lines.append(f"| {name} | " + " | ".join(f.count(v) for v in row) + " |")
    so = ext.get("sensitivity_sleep_only")
    if so:
        lines += ["", f"Sensitivity analysis (reference AHI counts only events starting in sleep): MAE {f.ci(so['mae'], 1, 'events/h')}, "
                      f"sensitivity {f.ci(so['screen15']['sensitivity'])}, specificity {f.ci(so['screen15']['specificity'])}."]
    mm = ext["minute_metrics"]["metrics"]["exclude"]
    lines += ["", "UCDDB minute-level metrics (non-abstained minutes, labels derived from scored events): "
                  f"AUROC {f.ci(mm['auroc'])}, sensitivity {f.ci(mm['sensitivity'])}, specificity {f.ci(mm['specificity'])}, "
                  f"ECE {f.ci(mm['ece'], 3)}.", ""]
    return lines


def _criteria_section(f: Fmt, data: dict[str, tuple[dict, dict]]) -> list[str]:
    rows = {}
    if "h1_models.json" in data:
        rows.update(data["h1_models.json"][1].get("criteria", {}))
    if "external_ucddb.json" in data:
        rows.update(data["external_ucddb.json"][1].get("criteria", {}))
    lines = ["## 4. Pre-registered criteria (our own bars, not regulatory)", "", "| ID | Criterion | Value | Status |",
             "|---|---|---|---|"]
    for cid in sorted(rows):
        c = rows[cid]
        status = "—" if f.hidden else c["status"]
        lines.append(f"| {cid} | {c['text']} | {f.num(c.get('value'), 3)} | {status} |")
    return lines + [""]


def _failures_section(f: Fmt, fail: dict[str, Any]) -> list[str]:
    cases = fail["cases"]
    n_fr = sum(1 for c in cases if c["direction"] == "false_reassurance")
    lines = ["## 5. Failure cases", "", f"{f.count(len(cases))} cases, of which {f.count(n_fr)} false reassurance "
             "(reference AHI ≥ 15 estimated < 15). Codes: " + "; ".join(f"{k} = {v}" for k, v in fail["codes"].items()), "",
             "| Record | Dataset | Codes | Direction | AHI ref | AHI est | Explanation |", "|---|---|---|---|---|---|---|"]
    for c in cases:
        lines.append(f"| {c['record_id']} | {c['dataset']} | {', '.join(c['codes'])} | {c['direction'] or ''} | "
                     f"{f.num(c['ahi_ref'], 1)} | {f.num(c['ahi_hat'], 1)} | {c['explanation'] or 'TODO (author)'} |")
    return lines + [""]


def _verification_section(checks: list[dict[str, Any]]) -> list[str]:
    lines = ["## 6. Data verification (EVAL_PROTOCOL §2 [UNVERIFIED] items)", "", "| ID | Status | Claim |", "|---|---|---|"]
    lines += [f"| {c['id']} | {c['status']} | {c['claim']} |" for c in checks]
    return lines + [""]


def _groups_section(f: Fmt, grp: dict[str, Any]) -> list[str]:
    d = grp.get("diagnostics", {})
    pr = d.get("pairwise_template_r_percentiles", {})
    return ["## 7. Subject grouping", "",
            f"Mode {grp['mode']}: {f.count(d.get('n_records', 0))} records in {f.count(grp['n_groups'])} groups; largest group "
            f"{f.count(d.get('largest_group_size', 0))} records. Merges by rule: "
            f"{', '.join(f'{k} {f.count(v)}' for k, v in d.get('merges_by_rule', {}).items()) or 'none'}. "
            "Pairwise ECG-template r (5/50/95th percentile): "
            f"{f.num(pr.get('p5'), 3)} / {f.num(pr.get('p50'), 3)} / {f.num(pr.get('p95'), 3)}.", ""]


def build_report(results_dir: str | Path) -> tuple[str, int]:
    """Return (markdown, exit_code). Sections: Provenance (commit, config hash, data_source, seed, protocol
    commit), Leakage table (L1/L2/H1/H1_record with CIs and gaps), Model comparison (B0/B1/M1/M2),
    External UCDDB (MAE, Bland-Altman, sens/spec @15, kappa, confusion, n insufficient), Pre-registered
    criteria MET/NOT MET, Failures, Data verification (which UNVERIFIED items held). Numbers formatted with
    CIs as "0.87 (0.83–0.90)"; AHI in "events/h"; AMI in "apnea-min/h".

    Exit code: 0 real results, 3 synthetic (numbers hidden), 2 nothing to report.
    """
    results_dir = Path(results_dir)
    data, synthetic = _load(results_dir)
    if not data:
        return "# Nidra report\n\nNo result files found.\n", EXIT_NO_RESULTS
    f = Fmt(hidden=synthetic)
    env = next(iter(data.values()))[0]
    title = "# SYNTHETIC SMOKE RUN — NO RESULTS" if synthetic else "# Nidra — evaluation report"
    lines = [title, ""]
    if synthetic:
        lines += ["> This run used the synthetic signal generator. It only proves that the code runs. Every number "
                  "below is replaced by a dash and nothing here may be quoted as a result.", ""]
    lines += ["## Provenance", "", f"- data_source: {env['data_source']}", f"- git commit: {env['git_commit']} "
              f"(dirty: {env['git_dirty']})", f"- config hash: {env['config_hash']} ({env['config_path']})",
              f"- seed: {env['seed']}", f"- created (UTC): {env['created_utc']}",
              f"- nidra {env['nidra_version']}, python {env['python']}", ""]
    if "leakage.json" in data:
        lines += _leakage_section(f, data["leakage.json"][1])
    if "h1_models.json" in data:
        lines += _models_section(f, data["h1_models.json"][1])
    if "external_ucddb.json" in data:
        lines += _external_section(f, data["external_ucddb.json"][1])
    if "h1_models.json" in data or "external_ucddb.json" in data:
        lines += _criteria_section(f, data)
    if "failures.json" in data:
        lines += _failures_section(f, data["failures.json"][1])
    if "data_verification.json" in data:
        lines += _verification_section(data["data_verification.json"][1]["checks"])
    if "apnea_ecg_subject_groups.json" in data:
        lines += _groups_section(f, data["apnea_ecg_subject_groups.json"][1])
    lines += ["---", "Not a diagnosis. Screening/triage research prototype; see EVAL_PROTOCOL.md §12 for what is not claimed.", ""]
    return "\n".join(lines), (EXIT_SYNTHETIC if synthetic else 0)


def write_report(results_dir: str | Path) -> int:
    """Write results/REPORT.md; return exit code from build_report."""
    text, code = build_report(results_dir)
    (Path(results_dir) / "REPORT.md").write_text(text, encoding="utf-8")
    return code
