# Nidra data contract (pipeline → results → web demo)

Machine-checkable versions: `docs/schemas/*.schema.json` (JSON Schema 2020-12). Files reference each other by
`$id` (`envelope.schema.json`, `ci.schema.json`); validate with `jsonschema` + a `referencing.Registry` built from
every file in `docs/schemas/`. `nidra.export.demo_json.export_demo` validates every file it writes; the test
`tests/test_export_schema.py` does the same on the synthetic smoke output.

General rules
- UTF-8 JSON, no NaN/Infinity (use `null`). Numbers: probabilities 3 dp, AHI/AMI 1 dp, metrics 3 dp.
- Units are fixed by field name: `ahi_*` events/hour; `ami_*` apnea-minutes/hour; `*_h` hours; `*_s` seconds;
  `hr_bpm` beats/min; `ecg` / `mv` millivolts; `edr` dimensionless (R amplitude / record median).
- Every file carries the provenance `envelope` (§1).

## 1. Envelope (every results/*.json and demo/data/*.json)

| field | type | meaning |
|---|---|---|
| schema_version | "1.0" | bump on breaking change |
| nidra_version | str | package version |
| dataset | str or [str] | "apnea-ecg", "ucddb", or both |
| data_source | "physionet" \| "synthetic" | set only by `nidra.data.registry` |
| protocol | str \| null | "L1", "L2", "H1", "H1_record", "E1" or null |
| git_commit, git_dirty | str, bool | "nogit" if not a repo |
| seed | int | global seed |
| config_hash | 64-hex | SHA-256 of canonical config JSON |
| config_path | str | e.g. configs/default.yaml |
| created_utc | ISO-8601 | |
| python, packages | str, {name: version} | |

**Guard**: `report.py` and `export_demo` call `provenance.assert_headline_allowed(envelope)`; synthetic → no
numbers (report) / refusal (demo, unless `--allow-synthetic-demo`, which sets `synthetic_watermark: true` and
writes to `demo/data_synthetic/`, never `demo/data/`). `scripts/check_results_provenance.py` must pass before
committing `results/` or deploying `demo/`.

## 2. results/ (pipeline outputs, committed after the real run)

| file | content |
|---|---|
| data_verification.json | U1–U7 checks (EVAL_PROTOCOL §2) |
| apnea_ecg_subject_groups.json | payload {groups: {record_id: group_id}, evidence: [...], mode, n_groups} |
| leakage.json | payload {protocols: {L1, L2, H1, H1_record}, gaps, n_records, n_minutes, deviations} |
| h1_models.json | payload {models: {B0, B1, M1, M2}, gaps_vs_B1, criteria} |
| external_ucddb.json | payload {mapping, per-record summary, mae, mae_recal, bland_altman, severity, screen15, minute_metrics, sensitivity_sleep_only, criteria} |
| failures.json | payload {cases: [...]} (explanations merged from human-written failure_notes.yaml) |
| oof_apnea_ecg_<protocol>.csv.gz, oof_ucddb_E1.csv.gz | out-of-fold minute predictions (columns in `nidra.experiments.common.run_cv`) |
| external_ucddb_per_record.csv | one row per UCDDB record |
| figures/*.png, *.svg | see `nidra.report.figures` |
| REPORT.md | generated text; README Evaluation section is copied from it by hand |

Result JSON layout: `{"envelope": {...}, "payload": {...}}`.
Metric-with-CI objects everywhere: `{"point", "lo", "hi", "B", "n_clusters", "method"}`.

## 3. demo/data/ (what the static site loads — envelope at top level next to the fields)

Load order: `manifest.json` first (headline numbers render from it in < 1 s), then the default night, then the
rest lazily.

```
demo/data/
  manifest.json        manifest.schema.json   headline + criteria + list of nights + file map + attribution
  leakage.json         leakage.schema.json    L1/L2/H1/H1_record metrics with CIs + gaps
  ahi_ucddb.json       ahi_ucddb.schema.json  25 records AHI ref vs est, MAE, Bland-Altman, 4x4 severity, screen@15
  calibration.json     calibration.schema.json reliability bins + risk-coverage for H1 and E1
  failures.json        failures.schema.json   F1–F4 cases, false_reassurance first, each links its night file
  nights/<id>.json     night.schema.json      per-minute arrays for one held-out night (+ 2 ECG snippets)
```

### 3.1 manifest.json (example, numbers are placeholders)
```json
{
  "envelope": {"schema_version": "1.0", "data_source": "physionet", "...": "..."},
  "synthetic_watermark": false,
  "protocol_commit": "abc1234",
  "headline": {
    "auroc_L1": {"point": null, "lo": null, "hi": null},
    "auroc_L2": {"point": null, "lo": null, "hi": null},
    "auroc_H1": {"point": null, "lo": null, "hi": null},
    "auroc_gap_L1_H1": {"point": null, "lo": null, "hi": null},
    "ucddb_ahi_mae": {"point": null, "lo": null, "hi": null},
    "ucddb_sens15": {"point": null, "lo": null, "hi": null},
    "ucddb_spec15": {"point": null, "lo": null, "hi": null},
    "n_ucddb_scored": 0, "n_ucddb_insufficient": 0
  },
  "criteria": [{"id": "C1", "text": "H1 minute AUROC CI lower bound >= 0.80", "status": "NOT EVALUATED", "value": null}],
  "nights": [{"record_id": "ucddb002", "dataset": "ucddb", "protocol": "E1", "file": "nights/ucddb002.json",
              "severity_ref": "moderate", "has_failure": false}],
  "files": {"leakage": "leakage.json", "ahi_ucddb": "ahi_ucddb.json", "calibration": "calibration.json", "failures": "failures.json"},
  "attribution": ["PhysioNet Apnea-ECG Database (Penzel et al. 2000), ODC-By 1.0", "PhysioNet UCDDB ...", "Goldberger et al. 2000 PhysioNet citation"]
}
```

### 3.2 nights/<record_id>.json (shape)
```json
{
  "envelope": {"...": "..."},
  "record_id": "x07", "dataset": "apnea-ecg", "protocol": "H1",
  "held_out_note": "H1 repeat 0 fold 2: subject group g03 (a05,a10,a20,x07) not in training",
  "minute_s": 60, "threshold": 0.41,
  "minutes": {"t_min": [0,1,2], "prob": [0.02,0.05,0.71], "label": [0,0,1], "abstain": [0,0,0],
              "sqi": [0.98,0.97,0.91], "hr_bpm": [61.2,60.8,66.0], "edr": [1.01,0.98,1.12], "stage": null},
  "summary": {"n_minutes": 3, "coverage": 1.0, "status": "ok", "ami_ref": 20.0, "ami_hat": 20.0,
              "ahi_ref": null, "ahi_hat": null, "severity_ref": null, "severity_hat": null,
              "minute_accuracy": 1.0, "minute_sensitivity": 1.0, "minute_specificity": 1.0},
  "ecg_snippets": [{"kind": "apnea", "start_s": 120.0, "fs": 100, "mv": [0.01, 0.02], "rpeaks": [57, 141]}],
  "failure_codes": []
}
```
Rules: all `minutes.*` arrays have identical length; `stage` is null for Apnea-ECG; `ahi_*`/`severity_*` are null
for Apnea-ECG (it has no event-level labels — the UI must not show an AHI for those nights, only AMI);
a night appears in the demo only if it was **held out** from the model that scored it.

Nights exported: all UCDDB records (E1) + `demo.n_nights_apnea_ecg` Apnea-ECG records (H1 repeat 0), chosen
deterministically by `select_demo_nights`. Size budget: < 60 KB per night, < 2.5 MB total.

## 4. Licences / attribution carried into the demo
Apnea-ECG: ODC-By 1.0 (verified on project page, E12). UCDDB: licence to be read from the project page at
download time [UNVERIFIED] and copied into `manifest.attribution`. Short ECG snippets of de-identified public
recordings only; no images of people.
