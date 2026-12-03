# Independent review — Nidra (tester: Opus, 2026-12-03)

Scope: commit `013e953` on `main`, plus the small fixes listed in §B. Nothing was committed or pushed.
No PhysioNet data was available (physionet.org blocked), so every check below runs on synthetic data, hand-made
cases or code reading.

## A. Verdict per check

| # | Check | Verdict |
|---|---|---|
| 0 | **A fresh clone of the commit works** | **FAIL (fixed in tree, needs `git add`)**: `.gitignore` line `data/` also ignored `nidra/data/`, so 9 modules (registry, loaders, subjects, synthetic, types, verify) are **not in the commit**. A fresh clone fails with `ModuleNotFoundError: No module named 'nidra.data'`. The same pattern would also have kept the real export `demo/data/` out of git, so Pages would have served the fixture. |
| 1 | `pytest -q`, smoke run exit 3, no numbers in report | PASS: 65 passed / 1 skipped (PhysioNet-only) before review, **80 passed / 1 skipped** after. Smoke exit 3 (~25 s). `REPORT.md` shows only dashes, with the heading "SYNTHETIC SMOKE RUN — NO RESULTS". Demo export is skipped. |
| 2 | Data leakage L1/L2/H1/E1 | PASS (code trace + new probes). Details in §C. |
| 3 | Metric correctness | PASS: hand-computed cases added in `tests/test_review.py` (AHI/TST, MAE, Bland-Altman, severity edges 5/15/30, sens/spec at 15, confusion, linear κ by formula, ECE, minute metrics, AMI). |
| 4 | Synthetic guard cannot be bypassed | **FAIL → partly fixed**. (a) A hand-written `{"ok": true}` stamp let synthetic files run as `physionet`. The result was a full numeric REPORT, exit 0, and an unwatermarked demo export. **Fixed.** (b) Editing `data_source` inside result JSONs by hand still gives a numeric report and passes `check_results_provenance.py`. Plain JSON cannot stop this; see risk R6. Demo export with synthetic data: refused without the flag; with the flag it is refused for `demo/data`, and for other folders it is watermarked and the page enters fixture mode. **PASS.** |
| 5 | Claims audit | PASS with notes: no performance number is claimed anywhere. Wording issues are listed in §E. |
| 6 | Real-data parser risks + subject merge | Listed in §F. The r ≥ 0.97 template rule is effectively always true on synthetic data. A safer rule is proposed. |
| 7 | Reproducibility | PASS within one environment: two smoke runs give identical hashes of all result JSON, CSV and OOF files (volatile envelope fields removed). Fresh venv from `requirements.txt` installs and runs (80 passed, smoke exit 3), **but** with unpinned versions (pandas 3.1.2 vs 3.0.5, numpy 2.5.5 vs 2.5.3, wfdb 5.16 vs 5.15) the `H1_record` predictions differ in one fold (max \|Δp\| = 0.087). Features are identical. See R7. |

## B. Edits made (all small; please review the diff)

1. `.gitignore`: `data/` changed to `/data/` and `cache/` to `/cache/` (root-anchored), with a comment on its own
   line. **Lead must now run `git add nidra/data` before the next commit.** Without it the committed repo does not import.
   Checked: a clean copy of tracked plus non-ignored files in a fresh venv gives 80 passed and smoke exit 3.
2. `nidra/data/registry.py` `is_verified`: a stamp now counts only if its `sha256sums_sha256` equals the
   SHA-256 of `SHA256SUMS.txt` in the folder, every data file the loaders read is listed there, and each one
   re-hashes to its listed value. The re-hash is cached once per process per stamp/sums mtime. Also, the synthetic
   writer now refuses any folder that contains a stamp file, valid or not.
3. `nidra/data/verify.py` `check_u2`: plausible-range checks (age 18–100, height 130–215 cm, weight 35–250 kg,
   sex M/F). The parser maps columns by token position, so a header with a unit token (e.g. `Length (min)`)
   shifts every value by one column. Before, U2 still reported "held" in that case.
4. `demo/js/charts.js` `drawLeaky`: in fixture/ghost mode the bar value labels and CI text are dashes. Before,
   the invented fixture AUROCs (L1 0.97 … H1 0.86, telling the expected story) were printed. Only the faint
   watermark marked them, and a screenshot or video frame could carry them.
5. Tests: `tests/conftest.py` gains `write_test_stamp()` (test-only, writes SHA256SUMS + matching stamp).
   `tests/test_data_layer.py::test_verify_data_reports_pass_and_fail_per_fact` uses it instead of a bare
   `{"ok": true}`. New file `tests/test_review.py` holds 15 tests: stamp forgery and tamper, hand-computed metrics, label-leak
   probes for H1/L2/E1, whole-cluster bootstrap, and the U2 column shift. A mutation check (training on all rows in
   `run_cv`) makes both leak probes fail, so the probes are not vacuous.

## C. Leakage trace (evidence)

- **Features** (`features/build.py`): each minute uses a ±2-min window of the same record. Labels are copied
  through only (`_passthrough_labels`). The existing test greps `nidra/signal` and `nidra/features` for label access.
- **Per-night normalisation** (`normalize_per_record`): median/IQR over the record's non-abstained minutes.
  `abstain` comes from SQI only, so the normalisation is label-free (it is transductive, as disclosed).
- **run_cv**: training rows = `train ∩ labelled ∩ ¬abstain`. `fit_calibrated` gets only those rows. The inner
  grouped OOF on them feeds both the isotonic map and the Youden threshold, and the base model is refit on them.
  Test rows are only predicted. Probe: flipping every test-row label leaves test predictions and per-fold
  thresholds bit-identical for H1 and L2.
- **H1**: `StratifiedGroupKFold` over subject groups plus `assert_no_group_overlap`, and the inner split also
  uses subject groups. The stratum (record has ≥10 % apnea minutes) uses labels only to assign folds. This is
  standard and is not information flowing into a model.
- **L1** (leaky on purpose): random minutes, inner split by record. **L2**: a/b/c→x, inner split by group.
- **E1**: final model, calibrator and threshold come from Apnea-ECG only (inner groups = subject groups). The
  AMI→AHI mapping comes from Apnea-ECG H1 held-out AMI against the documented AHI. UCDDB labels and reference AHI
  are used only for scoring, plus the clearly labelled LOO "recalibrated" secondary estimate. Probe: flipping
  UCDDB labels and changing all reference AHIs leaves the threshold, every `ahi_hat` and every minute `p` identical.
- **Bootstrap**: `_cluster_core` draws cluster ids (subject groups for Apnea-ECG, records for UCDDB) and
  concatenates whole clusters. Record-level stats resample records. Probe: each replicate size is a sum of whole
  cluster sizes.
- **Abstain threshold**: fixed in config (0.70), never fitted.

Minor, not leaks: (i) headline point = mean over 3 H1 repeats, but the CI comes from repeat 0 only, so a CI can
fail to contain its point, and C1 compares a repeat-0 lower bound. (ii) The E1 mapping reads
`results/oof_apnea_ecg_H1.csv.gz` from disk; if that file is stale (from another config) it is used silently.
(iii) The AMI→AHI fit uses AMI computed with per-fold thresholds, then is applied to AMI computed with the final
threshold. (iv) `severity_class` hard-codes 5/15/30 and ignores `cfg.ahi.severity_edges`.

## D. Guard attacks (commands and outcome)

- Attack A: rewrite `envelope.data_source` to `physionet` in every `results_smoke/*.json` copied to /tmp →
  `build_report` exit 0 with full numbers, and `check_results_provenance.py` says OK. **Not preventable in plain JSON.**
- Attack B: copy the synthetic folders, write `{"ok": true}` stamps, set `data.source: physionet` →
  before the fix: exit 0, numeric REPORT, 14 demo files without a watermark. After the fix: exit 4 (`DataNotAvailableError`).
  Remaining hole: someone who also writes a matching SHA256SUMS.txt and stamp still gets through. That would be
  deliberate fraud, not an accident.

## E. Claims audit (README, docs, demo)

No performance number appears anywhere outside the smoke output and the fixture. Items to fix in wording:
1. Demo, leaky panel: "Every person in a test fold is entirely absent from training." This holds only as far
   as the inferred grouping is right (§F). Suggest adding "as far as our inferred subject grouping can tell".
2. Demo, limits: "It tends to underestimate AHI in people who lie awake for long." This is an expectation from
   the design, not a measured result. Use "can", or support it with the UCDDB per-record wake fraction against the error.
3. Demo hero: "Pick a night the model never saw in training". This is true for nights (and for UCDDB people).
   For Apnea-ECG it does not mean an unseen person; see 1.
4. README "Score your own recording … `results/models/final_M2.joblib`": that folder is git-ignored, so judges
   cannot run it without a full real run. Either commit the model or say so.
5. README "936 million adults aged 30–69 (Benjafield 2019)" is a literature figure and is cited. "many published
   Apnea-ECG results test on the same people" is soft but cited (PMC8777653). Fine.
6. Fixture (`demo/data-fixture`) holds invented numbers that look like the hoped-for story (L1 0.97 > H1 0.86,
   MAE etc.). They are now dashed in the bar chart. Never record the video from fixture mode.
7. EVAL_PROTOCOL says "FROZEN before any PhysioNet data was loaded". True so far (no data could be loaded).
   The README protocol hash is still TODO.

## F. Real-data risks (formats not verified) and subject merging

Parsers whose assumptions are unchecked against real files:
- `apnea_ecg.load_additional_info`: header detection needs tokens exactly `age` and `sex`. Columns are mapped
  by **token position**, so units, multi-word headers or "Age(y)" would silently shift or drop columns (U2 now
  catches out-of-range values, but not a shift between two plausible columns, e.g. height↔weight). If parsing
  fails it returns an empty frame. Then there are **no demographics**, no contradiction check, and the template
  rule merges freely. Also unknown: whether the x records have demographics and whether AHI is present (AMI→AHI
  mapping falls back to identity).
- `apnea_ecg.load_record`: `.apn` minute = sample // 6000; symbols other than A/N are dropped. Assumes x01–x35
  `.apn` exist (U1).
- `ucddb.parse_respevt`: first token HH:MM:SS; type = first token in the map, else first alphabetic token;
  duration = first numeric token after the type. Breaks or misreads if: columns differ (e.g. a numeric column
  between type and duration), durations hold non-integer formats like `12.5s`, event types are spelled
  differently (`HYPOPNEA`, `OBS`), or event times are not in the EDF start-time frame. Midnight wrap adds 24 h to
  any event clock earlier than the start, so an event slightly before the start becomes +24 h and still counts in
  AHI_ref. U5 checks "events after end" only loosely (+60 s).
- `ucddb.parse_stages`: code→stage map {0 W, 1 REM, 2–5 N1–N4, 6–8 unknown} is unverified (U6 only checks that
  the codes are in the map, not what they mean). A swapped REM/N1 meaning would not change TST, but wrong
  Wake/artifact codes would bias every AHI_ref. Suggested extra check: REM share of TST 10–30 % and Wake
  concentrated at the start and end.
- `ucddb._read_edf_minimal`: assumes int16, `header_bytes` correct, units converted only from uV. Truncation is
  handled. The start date/time format is assumed `dd.mm.yy` / `hh.mm.ss`.
- Alignment of `_stage.txt` epoch 0 with EDF start is unverified. **AHI_ref (count/TST) is robust to it; UCDDB
  minute labels, minute metrics and the "sleep-only events" sensitivity analysis are not.**

Subject-merge rule (template r ≥ 0.97): **unsafe as specified.** On synthetic data the pairwise template r of
*different* people has p5 = 0.985, p50 = 0.997, so every pair passes 0.97. Only the demographic-contradiction
check stops merges (5 of 7 merges in smoke were template-only). Real Apnea-ECG templates are z-scored ±250 ms
QRS-dominated windows from the same lead and will very likely behave the same. With missing demographics,
union-find chaining can then build one giant group. That **makes H1 look worse**: one fold tests most records
after training on few. It inflates the L1−H1 "leakage gap", which is the project's headline story, so the error
runs in the convenient direction. The run only warns when the largest group exceeds 30 %.

Proposed safer rule:
1. Demographic match (when U2 holds) stays the primary rule. Template evidence only corroborates, or applies
   when demographics are missing.
2. Replace the fixed 0.97 with an empirical null: take r over pairs that are certainly different people
   (sex differs or age gap > 10 y) and merge only above its 99.5th percentile. Report the null.
3. Merge only mutual nearest neighbours with a margin over the second-best match, and (per the literature) only
   across released↔withheld (a/b/c ↔ x).
4. No transitive chaining for template-only merges (complete linkage: every pair in a group must pass), and cap
   group size (e.g. ≤ 4 nights).
5. Use a richer fingerprint: a non-z-scored P-QRS-T window (±400 ms), R/S ratio, QRS width, T polarity.
6. Add a control: H1 with **size-matched random groups**. If it moves AUROC like the derived grouping does, the
   "gap" comes from fold imbalance, not leakage.

## G. Remaining risks, ranked by how badly they could mislead a judge

1. **R1 — Repo as committed does not run** (`nidra/data` missing). A judge cloning gets an ImportError, or a
   Pages site in fixture mode if `demo/data` were also lost. Fixed in the tree; it **must be `git add`-ed**.
2. **R2 — Subject over-merging inflates the leakage gap** (§F). This is the headline claim and the error flatters
   it. Mitigate with the safer rule, the size-matched random-group control and the protocol's H1_record comparison
   (> 0.02 AUROC difference must be reported).
3. **R3 — additional-information.txt column shift or empty parse.** Wrong or absent demographics change grouping
   (R2) and the AMI→AHI mapping silently. Inspect `data_verification.json` U2 by eye before trusting H1.
4. **R4 — UCDDB parser assumptions** (event columns, stage codes, time origin). AHI_ref, the primary endpoint,
   depends on event counting and the Wake/artifact codes. Minute-level UCDDB numbers also depend on alignment.
5. **R5 — Fixture numbers in media.** Invented but plausible numbers (fixture failures, scatter, the formerly
   labelled bars) could end up in the video or screenshots. Record media only from a real `demo/data` export with
   no banner.
6. **R6 — Provenance is self-asserted JSON.** Hand edits pass `check_results_provenance.py`. Suggest: after the real
   download, commit the SHA-256 of each `SHA256SUMS.txt` into the repo and README, print it in REPORT, and require
   U1 and U3 "held" (70 and 25 records) before headline numbers.
7. **R7 — Unpinned dependencies.** Different minor versions change predictions (seen in H1_record, Δp up to 0.087
   on synthetic data). Commit a `requirements.lock` (`pip freeze`) from the machine that does the real run. The
   envelope already records versions.
8. **R8 — Point/CI mismatch** (mean of 3 repeats against a repeat-0 CI), stale-OOF mapping, hard-coded severity edges (§C).
9. **R9 — Wording** items in §E.
