# Build log (coder / Sonnet)

## Status by phase
| Phase | Status | Notes |
|---|---|---|
| 0 setup | done | editable install, imports clean. No git commit made (lead owns git). |
| 1 config + provenance | done | tests/test_config_provenance.py |
| 2 download / verify / provenance scripts | done | `download_data.py` (resume via Range, .part, checksums, `--only`), tested against a localhost HTTP server; real download blocked in sandbox (proxy 403, clear message, exit 1). `verify_data.py` + `nidra/data/verify.py` implement U1-U7 (PASS/FAIL/SKIP); only exercised on synthetic files. |
| 3 data layer | done | synthetic generator, wfdb/EDF writers, loaders, registry guard. |
| 4 signal | done | R-peak F1 >= 0.99 (neurokit + scipy) on synthetic; 8-h record signal stage ~1-2 s. |
| 5 features | done | 23 features, label-blindness tests. |
| 6 eval core | done | splits, subjects, metrics, bootstrap (cluster, paired, record, multi), AHI, failures. |
| 7 models + experiments | done | B0/B1/M1/M2, calibration, L1/L2/H1/H1_record, comparison, E1. |
| 8 run_all, report, figures, smoke | done | smoke finishes ~30 s, exit 3. |
| 9 real run | BLOCKED | needs physionet.org (proxy returns 403 here). |
| 10 demo export | exporter done (nidra/export/demo_json.py); site is another agent's. |
| 11 README | not mine; numbers must come from the real run. |
| 12 CNN | not done (optional). |

## Contract points
- `gaps[].ci.point` = metric(from) - metric(to), so L1 minus H1.
- calibration.json: `abstain_threshold`, `reliability{H1,E1}` (bin_lo, bin_hi, mean_pred, frac_pos, count, ece), `risk_coverage{H1,E1}` (sqi_cut, coverage, error).
- failures.json `night_file` is `nights/<id>.json` when the night was exported (all UCDDB nights, selected H1 nights, and every Apnea-ECG failure case), else null; exported nights are all listed in manifest.nights.
- Synthetic output refused unless `allow_synthetic`; never into `demo/data`.

## Remaining / risks
- U1-U7 and every loader format (additional-information.txt, UCDDB `_respevt`/`_stage`, EDF) are unverified against real files; run `scripts/verify_data.py` first and fix parser + synthetic writer together.
- Template-fingerprint rule (r >= 0.97) may over-merge subjects on real ECG (see Deviations D-5).
- Runtime on real data untested; expect minutes for features (joblib), tens of minutes for bootstraps at B = 2000.
- `results/failure_notes.yaml` must be written by the author.
- Deviations are listed in EVAL_PROTOCOL.md.
