# Nidra — implementation checklist for the coder (Sonnet)

Read first: `EVAL_PROTOCOL.md` (do not change it — add to its Deviations section if reality forces a change),
`ARCHITECTURE.md` §3–§5, `docs/DATA_CONTRACT.md`. Every function already exists as a stub whose docstring is
the spec. Implement in this order; do not start a phase until the previous phase's acceptance command passes.

Ground rules
- Replace `raise NotImplementedError  # TODO(sonnet)` bodies; keep signatures and docstrings (update docstring
  if you must change behaviour, then run `python scripts/gen_signatures.py nidra` and paste into ARCHITECTURE §6).
- Replace each `pytest.skip(TODO)` in tests/ with the real test described in its docstring. A phase is done
  when its tests pass and contain **no** `pytest.skip(TODO)`.
- No real-data numbers ever come from the sandbox unless `data/*/.nidra_verified.json` exists.
- Must run on Windows and Linux (pathlib only, no shell calls except `git`, `n_jobs` configurable).
- Commit after each phase (message `phase N: ...`). Do not commit `data/`, `cache/`.

Time budget (≈ 40 h of coding inside the 55 h window; the rest is the real run, demo, video, Devpost):

| Phase | Hours | Cut if late? |
|---|---|---|
| 0 Freeze + setup | 0.5 | never |
| 1 Config + provenance | 1 | never |
| 2 Download + verify scripts | 1.5 | never (user can start downloading early) |
| 3 Synthetic generator + loaders | 4 | never |
| 4 Signal | 3 | never |
| 5 Features | 3 | never |
| 6 Eval core (splits, subjects, metrics, bootstrap, ahi) | 4 | never |
| 7 Models + experiments | 4 | M1 last-to-cut; H1_record before M1 |
| 8 run_all + report + figures + smoke e2e | 4 | figures: keep leakage_gap, bland_altman, night timeline |
| 9 Real run (user PC or sandbox when allowed) | 2–4 wall | never |
| 10 Demo export + static site | 8 | keep 3D sea + 3 chapters minimum |
| 11 README + provenance check | 2 | never |
| 12 OPTIONAL M3 CNN | — | first to cut |

Cut order if behind: M3 → risk-coverage curve → H1 repeats 3→1 → H1_record → M1. Never cut: H1, E1, CIs,
envelope/synthetic guard, failure listing, Evaluation section.

---

## Phase 0 — Freeze + setup
- [ ] `pip install -r requirements.txt` (sandbox: add `--break-system-packages`); `pip install -e .`
- [ ] `git add -A && git commit -m "phase 0: architecture, frozen evaluation protocol, skeleton"`; write the hash
      into README "Protocol frozen at commit".
- Accept: `python -c "import nidra.run_all"` and `pytest -q` → all skipped, 0 errors.

## Phase 1 — config.py, provenance.py
- [ ] `load_config` (yaml.safe_load, dotted overrides, typo protection), `config_hash` (canonical JSON).
- [ ] `git_commit`, `package_versions`, `make_envelope`, `write_result` (allow_nan=False), `read_result`,
      `assert_headline_allowed`.
- Accept: `pytest -q tests/test_config_provenance.py` all pass. Envelope validates against
  `docs/schemas/envelope.schema.json`.

## Phase 2 — scripts/download_data.py, scripts/verify_data.py, scripts/check_results_provenance.py
- [ ] Download via urllib with proxy env respected, `.part` + rename, resume by checksum, retries.
- [ ] Only files listed in `SHA256SUMS.txt`; write `.nidra_verified.json` only if all match.
- [ ] `verify_data.py` implements U1–U7 checks exactly as its docstring lists; exit 1 on any "failed".
- [ ] `check_results_provenance.py` per its docstring.
- Accept: `python scripts/download_data.py --help` works; unit-test `parse_sha256sums` and `wanted_files` with a
  tiny inline SHA256SUMS text (add to tests/test_data_layer.py). In the sandbox the real download is expected
  to fail with a clear proxy/403 message (not a traceback). Tell the user the command to run on his PC.

## Phase 3 — data layer (synthetic.py, apnea_ecg.py, ucddb.py, registry.py)
- [ ] `generate_recording` per docstring (deterministic; CVHR in apnea runs; RSA; R-amplitude respiration;
      noisy minutes; `meta["true_rpeaks"]`).
- [ ] Writers `write_apnea_ecg_like` (wfdb.wrsamp/wrann) and `write_ucddb_like` (minimal EDF writer).
- [ ] Loaders + `read_edf_channel` (try wfdb EDF reader, fall back to `_read_edf_minimal`).
- [ ] `iter_recordings` — synthetic data are written to disk then read back through the real loaders.
- Accept: `pytest -q tests/test_data_layer.py` pass (physionet-marked test skipped in sandbox).

## Phase 4 — signal (preprocess.py, rpeaks.py, quality.py)
- [ ] bandpass, resample_to (exact length), fix_polarity, preprocess.
- [ ] detect_rpeaks (neurokit chunked + scipy fallback), rr_series, clean_rr, r_amplitudes, beat_template.
- [ ] beat_ok, minute_sqi, abstain_mask, record_insufficient.
- Accept: `pytest -q tests/test_signal.py` pass; R-peak F1 ≥ 0.99 on clean synthetic minutes; one 8-h synthetic
  record processes in < 60 s on CPU (print timing).

## Phase 5 — features (hrv.py, cvhr.py, edr.py, build.py)
- [ ] All 23 features; NaN rules as documented; per-record normalisation; joblib-parallel cached table.
- Accept: `pytest -q tests/test_features.py` pass, including the label-shuffle invariance test.

## Phase 6 — eval core (splits.py, subjects.py, metrics.py, bootstrap.py, ahi.py, failures.py)
- [ ] Splits L1/L2/H1 + `assert_no_group_overlap`; `StratifiedGroupKFold` for H1.
- [ ] Subject grouping with evidence log; modes conservative/record.
- [ ] Metrics (hand-checked), cluster/paired/record bootstrap, AHI functions, failure finder.
- Accept: `pytest -q tests/test_splits_subjects.py tests/test_metrics_bootstrap.py tests/test_ahi.py` pass.

## Phase 7 — models + experiments
- [ ] PriorBaseline, CVHRRule, make_model (M2 params only from config), fit_calibrated (inner grouped OOF →
      isotonic → Youden).
- [ ] run_cv, summarise_oof, run_leakage_study, run_model_comparison, train_final_model, run_external.
- Accept (synthetic, via a test you add in tests/test_end_to_end_smoke.py or a new test file):
  - B0 AUROC == 0.5 exactly; M2 AUROC on synthetic H1 > B0;
  - OOF contains every labelled minute exactly once per repeat;
  - all payload keys listed in the docstrings exist. Do NOT assert any leakage gap on synthetic data —
    synthetic results are not evidence; only the code paths are tested.

## Phase 8 — run_all, report, figures, smoke e2e
- [ ] `run_all.main` with stages, `--set` overrides, run_log.json, stage timings.
- [ ] report.py with synthetic refusal (exit 3, numbers replaced by "—").
- [ ] figures.py (watermark on synthetic).
- Accept: `python -m nidra.run_all --config configs/smoke.yaml` finishes < 5 min, exits 3, writes every file in
  DATA_CONTRACT §2; `pytest -q -m slow` passes; `pytest -q` → 0 skipped with TODO
  (`grep -rn "pytest.skip(TODO)" tests/` returns nothing).

## Phase 9 — real run (needs PhysioNet)
Where: the user's own PC (Windows likely) or the sandbox once egress to physionet.org is allowed.
- [ ] `python scripts/download_data.py --dataset all` → `.nidra_verified.json` ok in both roots.
- [ ] `python scripts/verify_data.py --config configs/default.yaml` → fix parsers if U4–U6 differ (synthetic
      writer must change together with the parser); record every change in EVAL_PROTOCOL.md "Deviations".
- [ ] `python -m nidra.run_all --config configs/default.yaml` from a **clean git tree** (git_dirty false).
- [ ] Human (the author) writes `results/failure_notes.yaml` — one line per failure case, especially every
      false-reassurance case; rerun `--stages failures,report,demo`.
- [ ] `python scripts/check_results_provenance.py results demo/data` passes; commit results/ and demo/data/.
- Accept: REPORT.md has no "—" placeholders; criteria table shows MET/NOT MET for all four.

## Phase 10 — demo (static site in demo/)
Follow ARCHITECTURE §4 and DESIGN_CONCEPT.md; use the `premium-3d-motion-ui` skill.
- [ ] `export_demo` + schema validation; `demo/index.html` loads `data/manifest.json` first.
- [ ] Chapters: hero (headline chips + "Not a diagnosis"), night playback (prob vs labels, abstain in saffron,
      ECG snippet), leaky vs honest, UCDDB AHI (scatter + confusion + Bland-Altman), failures, method & limits.
- [ ] 3D sea swell driven by `minutes.edr` and flattened on flagged minutes; cards small; WebGL fallback;
      reduced-motion; contrast ≥ 4.5:1; synthetic banner path tested with `demo/data_synthetic`.
- [ ] GitHub Actions workflow `.github/workflows/pages.yml` publishing `demo/` (not Cloudflare).
- Accept: opens from `python -m http.server -d demo` with no console errors; first meaningful paint < 2 s;
  Lighthouse performance ≥ 80 on desktop; every number visible in UI exists in demo/data JSON.

## Phase 11 — README + submission hygiene
- [ ] Fill every TODO in README from REPORT.md (numbers with CIs, units), add figures, attribution (verify the
      UCDDB citation and licence on its PhysioNet page), AI-use disclosure line, licence file (MIT suggested).
- [ ] Fresh-clone test: new venv → README commands → same `config_hash` and identical results JSON payloads
      (except created_utc) — document runtime.
- Accept: `grep -n "TODO" README.md` returns nothing; fresh-clone run reproduces.

## Phase 12 — OPTIONAL M3 1D-CNN
Only if Phases 0–11 are done with > 8 h left. torch CPU; input 5-min RR (4 Hz) + EDR; same H1/E1 protocol;
reported as an extra row, never as the headline.
