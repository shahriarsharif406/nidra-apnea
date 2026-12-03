# Nidra — Architecture

One sentence: per-minute features from one ECG lead → calibrated gradient-boosting classifier with an abstain
option → evaluated four ways (two leaky, two honest) → exported as JSON to a static 3D web demo.

Related docs: `EVAL_PROTOCOL.md` (what is measured, frozen), `docs/DATA_CONTRACT.md` + `docs/schemas/` (file
formats), `DESIGN_CONCEPT.md` (visual identity of the demo), `TASKS_FOR_SONNET.md` (build order).
Every **[UNVERIFIED]** tag refers to EVAL_PROTOCOL §2 items U1–U7.

## 1. Data flow

```
PhysioNet ──scripts/download_data.py──▶ data/<ds>/ + .nidra_verified.json (SHA-256 checked)
                                             │
  nidra.data.registry.iter_recordings ◀──────┘   (synthetic generator instead, if data.source=synthetic;
             │  Recording(ecg, fs, minute_labels, events, stages, meta, data_source)      stamped "synthetic")
             ▼
  nidra.signal.preprocess   bandpass 0.5–40 Hz → resample to 100 Hz (UCDDB 128→100) → polarity fix
  nidra.signal.rpeaks       R-peaks → RR (+validity) → R amplitude (EDR) → beat template
  nidra.signal.quality      per-beat OK → per-minute SQI → abstain (SQI < 0.70)
  nidra.features.*          per minute, ±2-min context: HRV(13) + CVHR(4) + EDR(6) = 23 features
  nidra.features.build      table rows = minutes; per-record label-free normalisation; cache csv.gz
             ▼
  nidra.data.subjects       Apnea-ECG subject groups (literature + demographics + ECG fingerprint, union-find)
             ▼
  nidra.eval.splits         L1 random minutes | L2 official a/b/c→x | H1 grouped 5-fold ×3 | (E1 = all→UCDDB)
  nidra.models.*            B0 prior, B1 CVHR rule, M1 logistic, M2 LightGBM; isotonic + Youden threshold
                            fitted on INNER grouped OOF of the training part only
  nidra.experiments.*       run_cv → OOF predictions → summarise (cluster bootstrap CIs)
             ▼
  nidra.eval.ahi            UCDDB: reference AHI (events/TST), AMI_hat → AHI_hat, Bland-Altman, severity κ
  nidra.eval.failures       F1–F4 cases
             ▼
  results/*.json (+envelope) ─▶ nidra.report (figures, REPORT.md; refuses synthetic headlines)
                             └▶ nidra.export.demo_json ─▶ demo/data/*.json ─▶ demo/ static site (GitHub Pages)
```

## 2. File tree

```
nidra-apnea/
  README.md                 submission README (skeleton; Evaluation filled from results/REPORT.md)
  ARCHITECTURE.md           this file
  EVAL_PROTOCOL.md          frozen evaluation protocol (commit before first real run)
  TASKS_FOR_SONNET.md       ordered implementation checklist
  DESIGN_CONCEPT.md         demo visual identity
  pyproject.toml  requirements.txt  .gitignore
  configs/default.yaml      real run (all numbers fixed a priori)
  configs/smoke.yaml        synthetic, ~2 min, exercises every stage
  scripts/download_data.py  HTTPS + SHA-256 verification → .nidra_verified.json
  scripts/verify_data.py    checks U1–U7 → results/data_verification.json
  scripts/check_results_provenance.py   pre-commit guard (no synthetic / dirty results)
  scripts/gen_signatures.py prints §6 of this file from the code
  nidra/
    __init__.py config.py provenance.py run_all.py predict.py
    data/      types.py registry.py apnea_ecg.py ucddb.py synthetic.py subjects.py
    signal/    preprocess.py rpeaks.py quality.py
    features/  hrv.py cvhr.py edr.py build.py
    models/    baselines.py feature_model.py calibration.py cnn.py(optional)
    eval/      splits.py metrics.py bootstrap.py ahi.py failures.py
    experiments/ common.py leakage.py external.py
    report/    figures.py report.py
    export/    demo_json.py
  tests/     conftest.py + 9 test modules (45 required tests, currently skip with TODO)
  docs/DATA_CONTRACT.md  docs/schemas/*.schema.json
  demo/      static site: index.html, assets/, data/ (exported JSON)
  results/   committed outputs of the real run: *.json, *.csv(.gz), figures/, REPORT.md
  data/ cache/  (git-ignored)
```

## 3. Key design decisions

| # | Decision | Why |
|---|---|---|
| D1 | Minute = unit; ±2-min context window | Matches Apnea-ECG labels; CVHR cycles are 25–120 s, need > 1 min to see |
| D2 | Hand-crafted features + LightGBM (M2) as primary; CNN optional | CPU-only, 55 h, explainable to judges ("what does this function do?"); B1 shows what the classical method gets |
| D3 | Per-record label-free feature normalisation | Removes gain/lead/baseline-HR differences between cohorts — the main cross-dataset risk. Disclosed as transductive |
| D4 | Calibrator + threshold from inner grouped OOF | Otherwise threshold selection leaks test information |
| D5 | Conservative subject merging (when in doubt, merge) | Over-merging costs a little data; under-merging leaks |
| D6 | AHI only on UCDDB; Apnea-ECG gets AMI (apnea-min/h) | Apnea-ECG has no event-level labels — honest units |
| D7 | Abstain by SQI only (fixed 0.70), not by model confidence | Keeps the abstain rule interpretable and not tuned on test |
| D8 | Cluster bootstrap over subjects/records | Minutes within a night are correlated; row bootstrap would fake narrow CIs |
| D9 | `data_source` stamped only by registry from a checksum stamp | Synthetic numbers can never become headlines |
| D10 | Static demo with precomputed held-out outputs; no upload app | Works in 1 s with no install; shows only evaluated, held-out nights |
| D11 | UCDDB 128 Hz → 100 Hz polyphase; polarity auto-flip; EDR divided by record-median R amplitude | Explicit dataset mapping (lead placement may differ [UNVERIFIED U4]) |

## 4. Demo plan (decided)

- **What**: static site in `demo/` (vanilla JS modules + Three.js r160+ from cdn.jsdelivr.net; charts in
  hand-written SVG or Chart.js from cdnjs). Loads only `demo/data/*.json` (DATA_CONTRACT §3). No backend.
- **Host**: GitHub Pages (Actions workflow publishing `demo/`) — free, no install for judges. Vercel as
  fallback. **Not Cloudflare.**
- **Look**: `DESIGN_CONCEPT.md` — realistic 3D sea at dusk; swell amplitude follows the selected night's
  breathing signal (EDR) and flattens on minutes the model flags; small glass cards that never cover the scene;
  WebGL fallback image; `prefers-reduced-motion` respected. Use the `premium-3d-motion-ui` skill when building.
- **First 60 s (also the video's first minute)**:
  0–5 s headline chips (H1 AUROC with CI, UCDDB AHI MAE events/h, "Not a diagnosis" chip) ·
  5–30 s a held-out night auto-plays: probability trace vs expert labels, abstained minutes in saffron, ECG
  snippet over the water · 30–45 s "Leaky vs honest" bar pair (L1/L2 vs H1) with the gap and CI ·
  45–60 s UCDDB AHI scatter + severity confusion; then the failures chapter (false reassurance first).
- **Night picker**: all 25 UCDDB nights (E1) + 6 Apnea-ECG nights (H1); Apnea-ECG nights show AMI, never AHI.
- **Synthetic guard in UI**: if `manifest.synthetic_watermark` is true, a full-width banner
  "SYNTHETIC DATA — NOT RESULTS" and all numbers greyed.
- **Streamlit upload app: SKIP.** Reasons: (1) needs a Python host with cold starts — breaks "works in first
  60 s"; (2) arbitrary uploaded ECGs have unknown lead/gain/fs, so outputs would be outside what was evaluated
  — contradicts the honesty angle; (3) privacy of uploaded health data; (4) time. Instead `python -m
  nidra.predict` lets a stranger score a WFDB/EDF file locally, with the disclaimer.

## 5. Conventions for the implementer

- Python ≥ 3.11 (sandbox: 3.13.18). Installed & verified 2026-12-03: numpy 2.5.3, scipy 1.18.1,
  scikit-learn 1.9.1, pandas 3.0.5 (copy-on-write — avoid chained assignment), lightgbm 4.7.0, neurokit2 0.3.0,
  wfdb 5.15.0 (`wfdb.io.convert.edf.read_edf` exists), pyyaml 6.0.3, jsonschema 4.26.0.
- All randomness via explicit `seed` arguments → `np.random.default_rng(seed)` / `random_state=seed`.
- `logging` (module loggers), no prints except CLIs. Type hints everywhere. No function > ~60 lines.
- Every public function keeps the docstring from the skeleton (judges may ask what a function does; the
  docstring is the answer). If behaviour changes, update the docstring and `python scripts/gen_signatures.py`.
- Never read `minute_labels`, `events`, or `stages` inside `nidra.signal` or `nidra.features` (test enforces).

## 6. Module and function specs

Generated by `python scripts/gen_signatures.py nidra` (first docstring line; the full spec is the docstring).

### `nidra/config.py`

- `load_config(path: str | Path, overrides: list[str] | None=None) -> dict[str, Any]` — Load a YAML config and apply dotted CLI overrides.
- `config_hash(cfg: dict[str, Any]) -> str` — SHA-256 hex digest of ``json.dumps(cfg_without__meta, sort_keys=True, separators=(",", ":"))``.

### `nidra/data/apnea_ecg.py`

- `list_records(root: str | Path) -> list[str]` — Return the records present under ``root`` (a .hea and .dat must exist), sorted, restricted to
- `load_additional_info(root: str | Path) -> pd.DataFrame` — Parse ``additional-information.txt`` into a DataFrame indexed by record_id.
- `load_record(root: str | Path, record_id: str, data_source: str) -> Recording` — Load one record with ``wfdb.rdrecord`` (channel 0) and ``wfdb.rdann(..., "apn")``.

### `nidra/data/registry.py`

- **class `DataNotAvailableError`** — PhysioNet data requested but not downloaded/verified. Message tells the user the exact command.
- `is_verified(root: str | Path) -> bool` — True iff ``root/.nidra_verified.json`` exists and its "ok" field is true.
- `iter_recordings(dataset: str, cfg: dict[str, Any], limit: int | None=None) -> Iterator[Recording]` — Yield Recordings for ``dataset`` in {"apnea-ecg", "ucddb"}.
- `load_recording(dataset: str, record_id: str, cfg: dict[str, Any]) -> Recording` — One recording by id, through the same checks as iter_recordings (verified PhysioNet files, or the
- `hash_id(record_id: str) -> int` — Stable small integer from a record id (crc32), used to derive per-person seeds.

### `nidra/data/subjects.py`

- **class `UnionFind`** — Plain union-find over record ids with ``union(a, b, rule, evidence)`` that also logs why.
- `__init__(self, items: list[str]) -> None` — 
- `union(self, a: str, b: str, rule: str, evidence: dict[str, Any]) -> None` — 
- `groups(self) -> dict[str, str]` — record_id -> group id "g00", "g01", ... (numbered by sorted smallest member).
- `demographic_match(a: pd.Series, b: pd.Series, cfg: dict[str, Any]) -> bool` — True if sex equal and |age|, |height|, |weight| within cfg["subjects"] tolerances (1 y, 2 cm, 3 kg).
- `demographic_contradiction(a: pd.Series, b: pd.Series) -> bool` — True if known sex differs or |age| > 3 y. Missing -> False.
- `template_similarity(t1: np.ndarray, t2: np.ndarray) -> float` — Pearson r between two z-scored beat templates of equal length, maximised over lags of ±3 samples.
- `derive_subject_groups(record_ids: list[str], info: pd.DataFrame, templates: dict[str, np.ndarray], cfg: dict[str, Any], mode: str='conservative') -> tuple[dict[str, str], list[dict[str, Any]]]` — Return (record_id -> group_id, evidence list).

### `nidra/data/synthetic.py`

- `generate_recording(record_id: str, seed: int, hours: float=1.0, fs: float | None=None, apnea_minute_fraction: float=0.3, noisy_minute_fraction: float=0.05, style: str='apnea-ecg', person_seed: int | None=None) -> Recording` — Make one synthetic night.
- `write_apnea_ecg_like(rec: Recording, out_dir: str | Path) -> None` — Write ``<id>.hea/.dat`` (wfdb.wrsamp, fmt 16) and ``<id>.apn`` (wfdb.wrann, symbols A/N at each minute
- `write_ucddb_like(rec: Recording, out_dir: str | Path) -> None` — Write ``<id>.rec`` (minimal EDF writer, ECG channel labelled "ECG", plus one dummy channel),
- `write_verified_stamp_is_forbidden() -> None` — Documentation-only guard: this module must never write ``.nidra_verified.json``. A test greps for it.

### `nidra/data/types.py`

- **class `RespEvent`** — One scored respiratory event.
- `counts_for_ahi(self) -> bool` — 
- **class `Recording`** — One overnight recording, already reduced to a single ECG lead.
- `n_minutes(self) -> int` — Number of complete 60-s epochs in the ECG.

### `nidra/data/ucddb.py`

- `list_records(root: str | Path) -> list[str]` — Read ``root/RECORDS`` (one id per line, e.g. "ucddb002"); keep ids whose .rec, _respevt.txt and
- `read_edf_channel(path: str | Path, channel_substr: str='ECG') -> tuple[np.ndarray, float, dt.datetime, str]` — Read one channel from an EDF file.
- `read_edf_header(path: str | Path) -> dict` — EDF header only (cheap, for verify_data): labels, units, samples per record, record count/length, start.
- `parse_respevt(path: str | Path, start: dt.datetime) -> list[RespEvent]` — Parse ``_respevt.txt``.
- `parse_stages(path: str | Path) -> np.ndarray` — One integer per line (ignore blanks/non-numeric) -> mapped through STAGE_CODE_MAP (unknown -> -1);
- `load_record(root: str | Path, record_id: str, data_source: str) -> Recording` — Assemble a Recording: ECG (native fs, typically 128 Hz [UNVERIFIED U4]), events, stages,

### `nidra/data/verify.py`

- `check_u1(root: Path) -> dict[str, Any]` — 
- `check_u2(root: Path) -> dict[str, Any]` — 
- `check_u3(root: Path) -> dict[str, Any]` — 
- `check_u4(root: Path) -> dict[str, Any]` — 
- `check_u5(root: Path) -> dict[str, Any]` — 
- `check_u6(root: Path) -> dict[str, Any]` — 
- `check_u7(root: Path, cfg: dict[str, Any]) -> dict[str, Any]` — 
- `run_verification(cfg: dict[str, Any]) -> list[dict[str, Any]]` — Run U1..U7; a dataset that is not downloaded/verified makes its checks 'not_checkable'.

### `nidra/eval/ahi.py`

- `severity_class(ahi: float | np.ndarray) -> int | np.ndarray` — Map AHI to 0..3 with left-closed bins: 5.0 -> 1, 15.0 -> 2, 30.0 -> 3. NaN -> -1.
- `events_to_minute_labels(events: list[RespEvent], n_minutes: int) -> np.ndarray` — int8 per minute: 1 if any event with counts_for_ahi overlaps [60m, 60m+60) by > 0 s, else 0.
- `reference_ahi(events: list[RespEvent], stages: np.ndarray, epoch_s: float=30.0, sleep_only_events: bool=False) -> dict[str, float]` — {"ahi", "n_events", "tst_h", "n_epochs_unknown"}. TST = count(stages in SLEEP_STAGES) * epoch_s / 3600.
- `estimate_ami(p: np.ndarray, threshold: float | np.ndarray, abstain: np.ndarray) -> dict[str, float]` — Apnea-minute index over non-abstained minutes: {"ami", "n_pred_apnea_min", "analysable_h", "coverage"}.
- `reference_ami(labels: np.ndarray) -> float` — Apnea-ECG reference: (# label==1 minutes) / (# labelled minutes / 60).
- `fit_ami_to_ahi(ami: np.ndarray, ahi: np.ndarray) -> tuple[float, float]` — Ordinary least squares ahi = a*ami + b (np.polyfit deg 1) on finite pairs; needs >= 5 pairs else
- `bland_altman(est: np.ndarray, ref: np.ndarray) -> dict[str, float]` — {"bias", "sd", "loa_lo", "loa_hi", "prop_bias_slope", "prop_bias_p", "n"} with diff = est - ref and
- `severity_agreement(est: np.ndarray, ref: np.ndarray) -> dict[str, Any]` — {"confusion": 4x4 list (rows = reference class, cols = estimated), "kappa_linear",

### `nidra/eval/bootstrap.py`

- `cluster_bootstrap(df: pd.DataFrame, cluster_col: str, stat_fn: Callable[[pd.DataFrame], float], B: int, seed: int, alpha: float=0.05) -> dict[str, Any]` — Point = stat_fn(df). Each replicate: draw len(clusters) cluster ids with replacement
- `paired_gap_bootstrap(df_a: pd.DataFrame, df_b: pd.DataFrame, cluster_col: str, stat_fn: Callable[[pd.DataFrame], float], B: int, seed: int, alpha: float=0.05) -> dict[str, Any]` — CI for stat(a) - stat(b) with the SAME resampled clusters applied to both frames in each replicate
- `record_bootstrap(values: dict[str, np.ndarray], stat_fn: Callable[..., float], B: int, seed: int, alpha: float=0.05) -> dict[str, Any]` — Bootstrap over records for recording-level stats (AHI MAE, bias, sens/spec at 15, kappa). ``values``
- `cluster_bootstrap_multi(df: pd.DataFrame, cluster_col: str, stats_fn: StatDict, B: int, seed: int, alpha: float=0.05) -> dict[str, dict[str, Any]]` — Like cluster_bootstrap but ``stats_fn(df)`` returns a dict of statistics computed on the SAME resample,
- `paired_gap_bootstrap_multi(df_a: pd.DataFrame, df_b: pd.DataFrame, cluster_col: str, stats_fn: StatDict, B: int, seed: int, alpha: float=0.05) -> dict[str, dict[str, Any]]` — Paired gap stats_fn(a)[k] - stats_fn(b)[k] for every key k with shared resampled clusters.

### `nidra/eval/failures.py`

- `find_failures(per_record: pd.DataFrame, cfg: dict[str, Any]) -> list[dict[str, Any]]` — per_record columns: dataset, record_id, protocol, ahi_ref, ahi_hat, coverage, status, minute_accuracy.
- `merge_failure_notes(cases: list[dict[str, Any]], notes_path: str | Path) -> list[dict[str, Any]]` — Fill ``explanation`` from the human-written YAML (record_id -> one line). Missing file -> unchanged.

### `nidra/eval/metrics.py`

- `youden_threshold(y: np.ndarray, p: np.ndarray) -> float` — Threshold maximising sensitivity + specificity - 1 over unique p values (sklearn roc_curve);
- `youden_cut(y: np.ndarray, score: np.ndarray) -> float` — Unclipped Youden cut-off for scores on any scale (used by the B1 rule); ties -> smallest cut.
- `ece(y: np.ndarray, p: np.ndarray, n_bins: int=10) -> float` — Expected calibration error, equal-width bins on [0,1], weighted by bin count.
- `reliability_bins(y: np.ndarray, p: np.ndarray, n_bins: int=10) -> dict[str, list]` — {"bin_lo", "bin_hi", "mean_pred", "frac_pos", "count"} — empty bins included with null means.
- `minute_metrics(y: np.ndarray, p: np.ndarray, threshold: float | np.ndarray, abstain: np.ndarray | None=None, abstain_policy: str='exclude') -> dict[str, float]` — Metrics at ``threshold``. Rows with y == -1 are always dropped.
- `weighted_kappa(a: np.ndarray, b: np.ndarray, n_classes: int=4, weights: str='linear') -> float` — Cohen's kappa with linear weights (sklearn.metrics.cohen_kappa_score(labels=range(n_classes))).
- `risk_coverage(y: np.ndarray, p: np.ndarray, threshold: float, sqi: np.ndarray, sqi_grid: np.ndarray | None=None) -> dict[str, list[float]]` — For each SQI cut c in grid (default 0..1 step 0.05): coverage = mean(sqi >= c), error = 1 - accuracy on

### `nidra/eval/splits.py`

- `split_L1_random_minutes(df: pd.DataFrame, n_folds: int, seed: int) -> list[Split]` — LEAKY on purpose: sklearn KFold(n_folds, shuffle=True, random_state=seed) over rows (minutes).
- `split_L2_official(df: pd.DataFrame) -> list[Split]` — LEAKY (shared subjects): single split, train = records starting a/b/c, test = records starting x.
- `split_H1_grouped(df: pd.DataFrame, group_col: str, n_folds: int, seed: int, apnea_fraction: float=0.1) -> list[Split]` — Subject-independent: StratifiedGroupKFold(n_folds, shuffle=True, random_state=seed) with stratum =
- `inner_group_folds(groups: np.ndarray, n_folds: int, seed: int) -> list[Split]` — GroupKFold after a seeded permutation of unique groups (for calibration/threshold, inside training).
- `assert_no_group_overlap(df: pd.DataFrame, splits: list[Split], group_col: str) -> None` — AssertionError naming the offending group if any group appears in both train and test of a fold.

### `nidra/experiments/common.py`

- `run_cv(df: pd.DataFrame, splits: list[Split], model_id: str, cfg: dict[str, Any], seed: int, inner_group_col: str, protocol: str, repeat: int=0) -> pd.DataFrame` — For each fold: rows with label in {0,1} and not abstained in train -> fit_calibrated(make_model(...)).
- `per_record_table(oof: pd.DataFrame) -> pd.DataFrame` — One row per record (first repeat): minute accuracy on non-abstained labelled minutes, AMI reference and
- `summarise_oof(oof: pd.DataFrame, cluster_col: str, cfg: dict[str, Any], seed: int) -> dict[str, Any]` — Minute metrics (both abstain policies) with cluster-bootstrap CIs for: auroc, accuracy, sensitivity,
- `attach_groups(df: pd.DataFrame, groups: dict[str, str]) -> pd.DataFrame` — Add the ``group`` column (subject group id) from a record_id -> group_id mapping.

### `nidra/experiments/external.py`

- `ucddb_references(cfg: dict[str, Any], cache_dir: str | Path) -> dict[str, dict[str, Any]]` — Reference AHI per UCDDB record from the scored events and the hypnogram (cached as JSON).
- `train_final_model(df_apnea: pd.DataFrame, cfg: dict[str, Any], results_dir: str | Path, model_id: str='M2')` — fit_calibrated on all labelled, non-abstained Apnea-ECG minutes with inner groups = subject groups.
- `run_external(df_apnea: pd.DataFrame, df_ucddb: pd.DataFrame, ucddb_refs: dict[str, dict[str, Any]], apnea_info: pd.DataFrame, cfg: dict[str, Any], results_dir: str | Path) -> dict[str, Any]` — 1) train_final_model; 2) predict every UCDDB minute; 3) per record: estimate_ami, status

### `nidra/experiments/leakage.py`

- `run_leakage_study(df: pd.DataFrame, cfg: dict[str, Any], results_dir: str | Path) -> dict[str, Any]` — Writes:
- `run_model_comparison(df: pd.DataFrame, cfg: dict[str, Any], results_dir: str | Path) -> dict[str, Any]` — H1 (conservative groups, all repeats) for B0, B1, M1, M2 -> results/h1_models.json payload

### `nidra/export/demo_json.py`

- `validator(schema_name: str) -> Draft202012Validator` — Validator for docs/schemas/<schema_name>.schema.json with $refs to the sibling schemas resolved.
- `select_demo_nights(per_record_apnea: Any, failures: list[dict[str, Any]], n: int) -> list[str]` — Deterministic pick of Apnea-ECG held-out (H1) nights: highest AMI_ref, lowest AMI_ref, median AMI_ref,
- `extract_ecg_snippets(record_id: str, dataset: str, oof_record: Any, cfg: dict[str, Any]) -> list[dict[str, Any]]` — Up to 2 snippets of 30 s preprocessed ECG at 100 Hz (mV, 3 dp) with R-peak indices: one from the
- `export_night(oof_record: Any, rec_meta: dict[str, Any], ecg_snippets: list[dict[str, Any]], summary: dict[str, Any], envelope: dict[str, Any], out_dir: str | Path) -> Path` — Write demo/data/nights/<record_id>.json (schema night.schema.json). Probabilities rounded to 3 dp,
- `export_demo(results_dir: str | Path, out_dir: str | Path, cfg: dict[str, Any], allow_synthetic: bool=False) -> list[Path]` — Write manifest.json, leakage.json, ahi_ucddb.json, calibration.json, failures.json, nights/*.json;

### `nidra/features/build.py`

- `build_feature_table(rec: Recording, cfg: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]` — Pipeline for one recording:
- `info_from_meta(metas: dict[str, dict]) -> pd.DataFrame` — Demographics table (index record_id) rebuilt from the per-record meta stored next to the feature cache,
- `normalize_per_record(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame` — Within each record_id: (x - median) / (IQR + 1e-9) using only that record's NON-abstained minutes
- `build_dataset_table(dataset: str, cfg: dict[str, Any], cache_dir: str | Path) -> tuple[pd.DataFrame, dict[str, dict]]` — Feature table for all records of ``dataset`` (via nidra.data.registry.iter_recordings).
- `features_cache_key(cfg: dict[str, Any]) -> str` — 12-hex key of everything that changes feature values (also keys other per-dataset caches).

### `nidra/features/cvhr.py`

- `window_cvhr_features(t_rr: np.ndarray, rr: np.ndarray, valid: np.ndarray, t0: float, t1: float, band: tuple[float, float]=(0.01, 0.05)) -> dict[str, float]` — CVHR features over a (default 5-min) window:

### `nidra/features/edr.py`

- `window_edr_features(t_beats: np.ndarray, amp: np.ndarray, valid: np.ndarray, t_rr: np.ndarray, rr: np.ndarray, t0: float, t1: float) -> dict[str, float]` — EDR features over [t0, t1):

### `nidra/features/hrv.py`

- `lomb_band_powers(t: np.ndarray, x: np.ndarray, bands: dict[str, tuple[float, float]], f_grid: np.ndarray | None=None) -> dict[str, float]` — Band powers of an unevenly sampled series via scipy.signal.lombscargle (mean removed,
- `window_hrv_features(t_rr: np.ndarray, rr: np.ndarray, valid: np.ndarray, t0: float, t1: float) -> dict[str, float]` — All HRV_FEATURES for valid RR with t0 <= t < t1. Bands: vlf 0.01–0.04, lf 0.04–0.15, hf 0.15–0.40 Hz.

### `nidra/models/baselines.py`

- **class `PriorBaseline`** — B0: predict_proba returns the training apnea prevalence for every row (AUROC = 0.5 by construction).
- `fit(self, X: np.ndarray, y: np.ndarray) -> 'PriorBaseline'` — 
- `predict_proba(self, X: np.ndarray) -> np.ndarray` — 
- **class `CVHRRule`** — B1: apdet-like single-feature rule on ``feature_index`` (column of cvhr_vlf_log in X).
- `__init__(self, feature_index: int=0) -> None` — 
- `fit(self, X: np.ndarray, y: np.ndarray) -> 'CVHRRule'` — 
- `predict_proba(self, X: np.ndarray) -> np.ndarray` — 

### `nidra/models/calibration.py`

- **class `CalibratedModel`** — base: fitted on all training rows. iso: IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
- `predict_proba(self, X: np.ndarray) -> np.ndarray` — Calibrated P(apnea minute), 1-D array.
- `fit_calibrated(factory: Callable[[], ClassifierMixin], X: np.ndarray, y: np.ndarray, groups: np.ndarray, cfg: dict[str, Any], seed: int) -> CalibratedModel` — 1) inner GroupKFold(cfg["eval"]["inner_folds"]) with seeded group permutation -> OOF raw scores;

### `nidra/models/cnn.py`

- `make_cnn(*args, **kwargs)` — Placeholder. Raise NotImplementedError until/unless the optional phase is reached.

### `nidra/models/feature_model.py`

- `make_model(model_id: str, cfg: dict[str, Any], seed: int, feature_names: list[str]) -> ClassifierMixin` — Return an unfitted estimator.

### `nidra/predict.py`

- `main(argv: list[str] | None=None) -> int` — Load model bundle, build a Recording (data_source "user"), build_feature_table, normalize_per_record,

### `nidra/provenance.py`

- **class `SyntheticDataError`** — Raised when headline numbers are requested from non-PhysioNet results.
- `git_commit(repo_dir: str | Path='.') -> tuple[str, bool]` — Return (commit SHA or "nogit", dirty flag) via ``git rev-parse HEAD`` / ``git status --porcelain``.
- `protocol_commit(repo_dir: str | Path | None=None) -> str` — Commit that last touched EVAL_PROTOCOL.md ("the commit where the protocol was frozen"), or "uncommitted".
- `package_versions() -> dict[str, str]` — Versions (importlib.metadata) of: numpy, scipy, scikit-learn, pandas, lightgbm, neurokit2, wfdb,
- `make_envelope(cfg: dict[str, Any], dataset: str | list[str], data_source: DataSource, protocol: str | None=None) -> dict[str, Any]` — Build the envelope dict.
- `write_result(path: str | Path, payload: dict[str, Any], envelope: dict[str, Any]) -> Path` — Write ``{"envelope": envelope, "payload": payload}`` as UTF-8 JSON (indent=1, allow_nan=False —
- `read_result(path: str | Path) -> tuple[dict[str, Any], dict[str, Any]]` — Inverse of write_result. Validates envelope keys exist; returns (envelope, payload).
- `assert_headline_allowed(envelope: dict[str, Any]) -> None` — Raise SyntheticDataError unless envelope["data_source"] == "physionet".
- `nan_to_none(obj: Any) -> Any` — Recursively replace NaN/Infinity floats by None (JSON null) in dicts/lists/numpy values.

### `nidra/report/figures.py`

- `fig_leakage_gap(leakage_payload: dict[str, Any], envelope: dict[str, Any], out_dir: str | Path) -> Path` — Bar/point chart: AUROC and accuracy with 95% CIs for L1, L2, H1, H1_record. File leakage_gap.*
- `fig_night_timeline(oof_record: Any, envelope: dict[str, Any], out_dir: str | Path, record_id: str) -> Path` — Probability trace vs expert minute labels (shaded), abstained minutes greyed, threshold line.
- `fig_bland_altman(per_record: Any, ba: dict[str, Any], envelope: dict[str, Any], out_dir: str | Path) -> Path` — UCDDB AHI Bland-Altman (mean vs difference, bias and LoA lines, AHI 15 marked). File bland_altman_ucddb.*
- `fig_ahi_scatter(per_record: Any, envelope: dict[str, Any], out_dir: str | Path) -> Path` — AHI_hat vs AHI_ref with identity line and severity bands 5/15/30. File ahi_scatter_ucddb.*
- `fig_reliability(bins_by_protocol: dict[str, dict], envelope: dict[str, Any], out_dir: str | Path) -> Path` — Reliability diagram H1 vs E1. File reliability.*
- `fig_severity_confusion(confusion: list[list[int]], envelope: dict[str, Any], out_dir: str | Path) -> Path` — 4x4 counts heat map with numbers in cells. File severity_confusion_ucddb.*
- `make_all_figures(results_dir: str | Path) -> list[Path]` — Read results/*.json and OOF files, call every fig_* above, return paths written.

### `nidra/report/report.py`

- **class `Fmt`** — Number formatting; with ``hidden`` every number becomes a dash so synthetic output can carry no result.
- `__init__(self, hidden: bool) -> None` — 
- `num(self, x: Any, nd: int=2) -> str` — 
- `ci(self, d: dict[str, Any] | None, nd: int=2, unit: str='') -> str` — 
- `count(self, x: Any) -> str` — 
- `build_report(results_dir: str | Path) -> tuple[str, int]` — Return (markdown, exit_code). Sections: Provenance (commit, config hash, data_source, seed, protocol
- `write_report(results_dir: str | Path) -> int` — Write results/REPORT.md; return exit code from build_report.

### `nidra/run_all.py`

- **class `Context`** — Everything a stage needs; tables are loaded lazily from the cache so any stage can run alone.
- `__init__(self, cfg: dict[str, Any], allow_synthetic_demo: bool) -> None` — 
- `table(self, dataset: str) -> tuple[pd.DataFrame, dict]` — 
- `groups(self) -> dict[str, str]` — 
- `grouped_apnea(self) -> pd.DataFrame` — 
- `stage_verify(ctx: Context) -> int` — Real data: run U1-U7 (results/data_verification.json) and stop if a UCDDB parsing fact (U4-U6) failed.
- `stage_features(ctx: Context) -> int` — 
- `stage_subjects(ctx: Context) -> int` — 
- `stage_leakage(ctx: Context) -> int` — 
- `stage_models(ctx: Context) -> int` — 
- `stage_external(ctx: Context) -> int` — 
- `stage_failures(ctx: Context) -> int` — 
- `stage_figures(ctx: Context) -> int` — 
- `stage_report(ctx: Context) -> int` — 
- `stage_demo(ctx: Context) -> int` — 
- `main(argv: list[str] | None=None) -> int` — argparse: --config (required), --stages (comma list, default all), --set key=value (repeatable,

### `nidra/signal/preprocess.py`

- **class `PreprocessedECG`** — ecg: float32 at fs (=target fs); flipped: polarity was inverted; native_fs: fs before resampling.
- `bandpass(ecg: np.ndarray, fs: float, lo: float=0.5, hi: float=40.0, order: int=3) -> np.ndarray` — Zero-phase Butterworth band-pass (scipy.signal.butter(output="sos") + sosfiltfilt). NaNs -> 0 first.
- `resample_to(ecg: np.ndarray, fs_in: float, fs_out: float=100.0) -> np.ndarray` — Polyphase resample (scipy.signal.resample_poly) using the exact rational ratio from
- `fix_polarity(ecg: np.ndarray, fs: float) -> tuple[np.ndarray, bool]` — Flip sign if the dominant QRS deflection is negative: compare median of the 99.5th percentile vs
- `preprocess(rec: Recording, target_fs: float=100.0, band: tuple[float, float]=(0.5, 40.0)) -> PreprocessedECG` — bandpass at native fs -> resample to target_fs -> fix_polarity. Length must stay a whole number of

### `nidra/signal/quality.py`

- `beat_ok(ecg: np.ndarray, peaks: np.ndarray, fs: float, template: np.ndarray, rr_valid: np.ndarray, min_corr: float=0.8) -> np.ndarray` — Boolean per beat: beat window correlates with ``template`` at r >= min_corr AND the RR ending at this
- `minute_sqi(peaks: np.ndarray, ok: np.ndarray, fs: float, n_minutes: int, min_beats: int=30) -> np.ndarray` — float32 per minute: (# ok beats in minute) / (# detected beats in minute); 0.0 if fewer than
- `abstain_mask(sqi: np.ndarray, threshold: float=0.7) -> np.ndarray` — True where sqi < threshold.
- `record_insufficient(abstain: np.ndarray, max_fraction: float=0.3) -> bool` — True if more than ``max_fraction`` of minutes abstain -> record reported as "insufficient_signal".

### `nidra/signal/rpeaks.py`

- `detect_rpeaks(ecg: np.ndarray, fs: float, method: str='neurokit') -> np.ndarray` — R-peak sample indices (int64, strictly increasing).
- `rr_series(peaks: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]` — (t_s, rr_s): rr[i] = (peaks[i+1]-peaks[i])/fs, timestamped at peaks[i+1]/fs.
- `clean_rr(t: np.ndarray, rr: np.ndarray, lo: float=0.33, hi: float=2.0, max_rel_change: float=0.3) -> np.ndarray` — Boolean valid mask: lo <= rr <= hi and |rr - median of 5 neighbours| / median < max_rel_change.
- `r_amplitudes(ecg: np.ndarray, peaks: np.ndarray, fs: float) -> np.ndarray` — R amplitude per beat = ecg[peak] - median(ecg[peak-0.2s : peak-0.05s]) (local baseline in PR segment).
- `beat_template(ecg: np.ndarray, peaks: np.ndarray, fs: float, half_window_s: float=0.25, max_beats: int=2000) -> np.ndarray` — Median beat (z-scored) over up to ``max_beats`` beats with clean neighbouring RR; length
- `resolve_method(method: str) -> str` — The detector that will really run: "neurokit" silently becomes "scipy" if neurokit2 is not installed.

