# Nidra — evaluation report

## Provenance

- data_source: physionet
- git commit: 3af08b0cd8f078725e447467e78b49d69bb7e48a (dirty: False)
- config hash: 3ad70f37997fd938f3d24b2957874e56f262b2a6a435a721f41020af0732fe16 (configs/default.yaml)
- seed: 20261204
- created (UTC): 2026-12-03T16:27:47Z
- nidra 0.1.0, python 3.13.18

## 1. Leaky vs honest evaluation (Apnea-ECG, per-minute labels)

70 records, 34271 labelled minutes, 32 derived subject groups. Metrics on non-abstained minutes; 95% cluster-bootstrap CIs (clusters = subject groups).

| Protocol | Leaks people? | AUROC | Accuracy | Sensitivity | Specificity | Accuracy, abstained = negative |
|---|---|---|---|---|---|---|
| L1 random minutes | yes | 0.92 (0.90–0.93) | 0.83 (0.82–0.85) | 0.85 (0.81–0.88) | 0.82 (0.81–0.84) | 0.83 (0.81–0.84) |
| L2 official split | yes (shared subjects) | 0.84 (0.82–0.86) | 0.76 (0.74–0.78) | 0.75 (0.71–0.79) | 0.77 (0.74–0.81) | 0.76 (0.74–0.79) |
| H1 subject-grouped | no | 0.83 (0.79–0.86) | 0.75 (0.72–0.78) | 0.77 (0.70–0.82) | 0.74 (0.72–0.77) | 0.75 (0.73–0.78) |
| H1 record-level groups (sensitivity) | partly | 0.86 (0.83–0.88) | 0.78 (0.75–0.80) | 0.78 (0.72–0.83) | 0.77 (0.75–0.80) | 0.78 (0.75–0.80) |

| Gap (paired bootstrap) | AUROC | Accuracy | Sensitivity | Specificity |
|---|---|---|---|---|
| L1-H1 | 0.09 (0.06–0.12) | 0.08 (0.06–0.10) | 0.08 (0.04–0.12) | 0.08 (0.06–0.10) |
| L2-H1 | 0.01 (-0.02–0.03) | 0.01 (-0.01–0.03) | -0.03 (-0.07–0.02) | 0.03 (0.01–0.06) |

## 2. Model comparison under H1 (subject-independent)

| Model | AUROC | Accuracy | Sensitivity | Specificity | ECE | AUROC gap vs B1 |
|---|---|---|---|---|---|---|
| B0 | 0.38 (0.26–0.51) | 0.39 (0.27–0.50) | 1.00 (1.00–1.00) | 0.00 (0.00–0.00) | 0.106 (0.033–0.215) | -0.25 (-0.32–-0.16) |
| B1 | 0.63 (0.56–0.70) | 0.63 (0.58–0.68) | 0.70 (0.64–0.77) | 0.58 (0.54–0.64) | 0.057 (0.030–0.150) | — |
| M1 | 0.67 (0.61–0.73) | 0.63 (0.58–0.68) | 0.77 (0.71–0.82) | 0.55 (0.50–0.61) | 0.017 (0.017–0.136) | 0.05 (0.01–0.08) |
| M2 | 0.83 (0.79–0.86) | 0.75 (0.72–0.78) | 0.77 (0.70–0.82) | 0.74 (0.72–0.77) | 0.026 (0.022–0.100) | 0.20 (0.14–0.26) |

B0 = prior, B1 = classical CVHR rule, M1 = logistic regression, M2 = LightGBM (primary).

## 3. External validation: UCDDB (different hospital and country), AHI in events/h

25 records scored, 0 excluded for insufficient signal (listed under Failures). AMI→AHI mapping: AHI = 2.083 × AMI + -28.05 (source: apnea-ecg-doc-ahi).

| Quantity | Value (95% CI) |
|---|---|
| **MAE of AHI (primary endpoint)** | 15.8 (10.7–21.5) events/h |
| MAE, recalibrated leave-one-out (secondary) | 15.0 (10.1–21.0) events/h |
| Bland-Altman bias (estimate − reference) | 8.3 (0.9–16.1) events/h |
| Limits of agreement | -31.7 to 48.3 events/h |
| Proportional-bias slope | -0.06 (p = 0.803) |
| Sensitivity, AHI ≥ 15 | 0.93 (0.77–1.00) |
| Specificity, AHI ≥ 15 | 0.27 (0.00–0.57) |
| Severity agreement, linear-weighted κ | 0.29 (0.06–0.54) |
| Exact severity-class agreement | 0.44 |

Severity confusion (rows = reference, columns = estimate; normal / mild / moderate / severe):

| Reference \ Estimate | normal | mild | moderate | severe |
|---|---|---|---|---|
| normal | 0 | 0 | 1 | 1 |
| mild | 0 | 3 | 5 | 1 |
| moderate | 0 | 1 | 2 | 3 |
| severe | 0 | 0 | 2 | 6 |

Sensitivity analysis (reference AHI counts only events starting in sleep): MAE 15.9 (10.6–21.7) events/h, sensitivity 0.92 (0.75–1.00), specificity 0.25 (0.00–0.50).

UCDDB minute-level metrics (non-abstained minutes, labels derived from scored events): AUROC 0.72 (0.68–0.76), sensitivity 0.72 (0.66–0.78), specificity 0.60 (0.54–0.66), ECE 0.131 (0.079–0.185).

## 4. Pre-registered criteria (our own bars, not regulatory)

| ID | Criterion | Value | Status |
|---|---|---|---|
| C1 | H1 M2 minute AUROC 95% CI lower bound >= 0.8 | 0.788 | NOT MET |
| C2 | E1 sensitivity for AHI >= 15 point estimate >= 0.85 with specificity >= 0.5 | 0.929 | NOT MET |
| C3 | H1 M2 ECE <= 0.05 | 0.026 | MET |
| C4 | H1 M2 - B1 AUROC gap: 95% CI excludes 0 | 0.203 | MET |

## 5. Failure cases

23 cases, of which 1 false reassurance (reference AHI ≥ 15 estimated < 15). Codes: F1 = severity crosses the AHI-15 boundary; F2 = |AHI error| > 15 events/h; F3 = insufficient signal (>30% minutes abstained); F4 = per-record minute accuracy < 0.60 (Apnea-ECG, H1)

| Record | Dataset | Codes | Direction | AHI ref | AHI est | Explanation |
|---|---|---|---|---|---|---|
| ucddb013 | ucddb | F1 | false_reassurance | 15.8 | 9.9 | Reference 15.8 vs estimate 9.9 events/h: just above the 15 cut-off, estimated below it. The only false reassurance; cause not investigated. |
| ucddb005 | ucddb | F1, F2 | false_alarm | 13.2 | 29.4 | Reference 13.2 vs estimate 29.4: overestimated, moves a mild night into the severe range. Cause not investigated. |
| ucddb008 | ucddb | F1, F2 | false_alarm | 4.6 | 50.4 | Reference 4.6 vs estimate 50.4: largest overestimate (a near-normal night called severe). Cause not investigated; signal quality was not flagged. |
| ucddb009 | ucddb | F1 | false_alarm | 12.4 | 17.9 | Reference 12.4 vs estimate 17.9: small overestimate that crosses the 15 cut-off. Cause not investigated. |
| ucddb011 | ucddb | F1, F2 | false_alarm | 7.7 | 59.2 | Reference 7.7 vs estimate 59.2: large overestimate (mild night called severe). Cause not investigated. |
| ucddb017 | ucddb | F1 | false_alarm | 11.9 | 17.9 | Reference 11.9 vs estimate 17.9: small overestimate that crosses the 15 cut-off. Cause not investigated. |
| ucddb018 | ucddb | F1 | false_alarm | 2.2 | 16.6 | Reference 2.2 vs estimate 16.6: normal night called moderate. Cause not investigated. |
| ucddb021 | ucddb | F1 | false_alarm | 12.9 | 21.8 | Reference 12.9 vs estimate 21.8: overestimate that crosses the 15 cut-off. Cause not investigated. |
| ucddb022 | ucddb | F1 | false_alarm | 7.0 | 17.1 | Reference 7.0 vs estimate 17.1: overestimate that crosses the 15 cut-off. Cause not investigated. |
| a18 | apnea-ecg | F4 |  | n/a | n/a | Per-record minute accuracy under 0.60 in subject-grouped testing. Cause not investigated. |
| b04 | apnea-ecg | F3 |  | n/a | n/a | More than 30% of minutes abstained for low signal quality (SQI < 0.70); the abstain rule fired as designed. |
| c02 | apnea-ecg | F4 |  | n/a | n/a | Per-record minute accuracy under 0.60 in subject-grouped testing. Cause not investigated. |
| c04 | apnea-ecg | F3 |  | n/a | n/a | More than 30% of minutes abstained for low signal quality (SQI < 0.70); the abstain rule fired as designed. |
| c08 | apnea-ecg | F3 |  | n/a | n/a | More than 30% of minutes abstained for low signal quality (SQI < 0.70); the abstain rule fired as designed. |
| ucddb003 | ucddb | F2 |  | 51.3 | 19.3 | Reference 51.3 vs estimate 19.3: severe night underestimated by 32 events/h. Cause not investigated. |
| ucddb010 | ucddb | F2 |  | 33.6 | 16.1 | Reference 33.6 vs estimate 16.1: underestimated by 17.5 events/h. Cause not investigated. |
| ucddb020 | ucddb | F2 |  | 15.0 | 55.2 | Reference 15.0 vs estimate 55.2: overestimated by 40 events/h. Cause not investigated. |
| ucddb023 | ucddb | F2 |  | 39.6 | 73.5 | Reference 39.6 vs estimate 73.5: overestimated by 34 events/h; same severity class. Cause not investigated. |
| ucddb024 | ucddb | F2 |  | 24.7 | 60.9 | Reference 24.7 vs estimate 60.9: overestimated by 36 events/h. Cause not investigated. |
| ucddb025 | ucddb | F2 |  | 94.8 | 78.6 | Reference 94.8 vs estimate 78.6: underestimated by 16 events/h; still severe, so no clinical class change. |
| ucddb027 | ucddb | F2 |  | 55.3 | 40.2 | Reference 55.3 vs estimate 40.2: underestimated by 15 events/h; still severe. |
| x11 | apnea-ecg | F4 |  | n/a | n/a | Per-record minute accuracy under 0.60 in subject-grouped testing. Cause not investigated. |
| x29 | apnea-ecg | F3, F4 |  | n/a | n/a | More than 30% of minutes abstained and, on the rest, minute accuracy under 0.60. Cause not investigated. |

## 6. Data verification (EVAL_PROTOCOL §2 [UNVERIFIED] items)

| ID | Status | Claim |
|---|---|---|
| U1 | held | Apnea-ECG: all 70 records have a .apn file (incl. x01-x35) and are 100 Hz single-lead |
| U2 | held | Apnea-ECG additional-information.txt holds per-record age, sex, height, weight (and maybe AHI/AI/HI) |
| U3 | held | UCDDB has 25 records ucddbNNN listed in RECORDS |
| U4 | held | UCDDB .rec is EDF with exactly one channel labelled ECG, sampled at 128 Hz |
| U5 | held | UCDDB _respevt.txt: clock time, event type, duration; origin = EDF start; no events after the recording |
| U6 | held | UCDDB _stage.txt: one integer code per 30-s epoch; codes are the ones in STAGE_CODE_MAP |
| U7 | failed | Apnea-ECG subject overlap {x07,a05,a10,a20}: members exist and their ECG templates agree |

## 7. Subject grouping

Mode conservative: 70 records in 32 groups; largest group 4 records. Merges by rule: demographic 52, literature 3. Pairwise ECG-template r (5/50/95th percentile): 0.475 / 0.837 / 0.962.

---
Not a diagnosis. Screening/triage research prototype; see EVAL_PROTOCOL.md §12 for what is not claimed.
