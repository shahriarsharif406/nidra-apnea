# Nidra — Evaluation Protocol (pre-registered)

Status: **FROZEN before any PhysioNet data was loaded.** Commit this file before the first real run and quote its
git hash in the README. Any later change goes in the "Deviations" section at the bottom with a reason — never
silently.

Legend: **[UNVERIFIED]** = a fact taken from documentation/papers that could not be checked against the data in
the build sandbox (PhysioNet was blocked). `scripts/verify_data.py` must check each one and write
`results/data_verification.json`; the README reports which ones held.

---

## 1. Question

Can one ECG lead, recorded overnight, flag (a) which minutes contain apnea/hypopnea and (b) which people have
moderate-to-severe sleep apnea (AHI ≥ 15 events/h) — **when the people tested are never seen in training**? And how
much do the usual leaky evaluations overstate the answer?

## 2. Datasets

| Role | Dataset | What we use | Labels |
|---|---|---|---|
| Development + leakage study | PhysioNet **Apnea-ECG** 1.0.0 (Penzel et al. 2000), ODC-By | 70 records: `a01–a20`, `b01–b05`, `c01–c10` ("released"), `x01–x35` ("withheld/test"). Single ECG, 100 Hz, 16-bit. Files `.dat`, `.hea`, `.apn`, `additional-information.txt`. We do **not** use the shipped `.qrs` (documented to contain errors) — we detect R-peaks ourselves. | Per-minute A/N (`.apn`) |
| External validation | PhysioNet **UCDDB** (St. Vincent's University Hospital / University College Dublin) | 25 full PSGs; ECG channel only as model input. Respiratory events + hypnogram used **only** to build reference labels. | Event-level respiratory events; 30-s sleep stages |

Facts to verify **[UNVERIFIED]**:
- U1 Apnea-ECG: all 70 records have a `.apn` file (incl. `x01–x35`) and all are 100 Hz single-lead.
- U2 Apnea-ECG: `additional-information.txt` contains per-record age, sex, height, weight, and (possibly) AHI/AI/HI. Which records it covers.
- U3 UCDDB: 25 records `ucddbNNN` (numbers not contiguous; read the `RECORDS` file, never hard-code).
- U4 UCDDB: `.rec` is EDF; ECG channel label contains "ECG"; ECG sampling rate (docs suggest 128 Hz). Lead is a modified V2-type chest lead — Apnea-ECG lead placement may differ.
- U5 UCDDB `_respevt.txt`: columns include clock time (HH:MM:SS), event type (e.g. `APNEA-O`, `APNEA-C`, `APNEA-M`, `HYP-O`, `HYP-C`, `HYP-M`, `PB`, …), duration (s). Time origin = EDF header start time; events after midnight wrap.
- U6 UCDDB `_stage.txt`: one integer per 30-s epoch, codes 0=Wake, 1=REM, 2–5=NREM1–4, 6/7/8 = artifact/indeterminate/movement (exact mapping to be read from docs page).
- U7 Subject overlap in Apnea-ECG: some `x` records are second nights of `a/b/c` subjects. Literature (Sensors 2022, PMC8777653) reports e.g. x07 overlapping a05/a10/a20. The full mapping is **not** published in the data.

If U1 fails (no `x` labels): L2 is dropped and H1 runs on the 35 released records only. Record the deviation.

## 3. Unit of analysis and labels

- **Minute**: 60-s non-overlapping epochs aligned to record start (Apnea-ECG convention). Features may use a
  context window of ±`context_min` minutes (default 2 → 5-min window) from the **same record**.
- **Apnea-ECG minute label**: from `.apn` (A=1, N=0).
- **UCDDB minute label** (derived, same definition as Apnea-ECG as far as documented): minute = 1 if **any**
  apnea or hypopnea event (all subtypes: obstructive, central, mixed) overlaps the minute by > 0 s; `PB`
  (periodic breathing) and other non-apnea/hypopnea codes do **not** count. Minutes in Wake/artifact are kept for
  minute-level metrics but flagged.
- **Recording**: one night = one record.
- **Subject group** (Apnea-ECG only): see §4.

## 4. Subject groups for Apnea-ECG (how we stop people leaking across splits)

The data do not ship a subject ID. We derive groups **conservatively** — merging two records wrongly only costs a
little training data; failing to merge a real repeat subject leaks. Union-find over these rules:

1. **Literature rule**: merge `{x07, a05, a10, a20}` (from U7). [UNVERIFIED — kept even if other rules disagree.]
2. **Demographic rule** (if U2 holds): merge two records if sex equal, |age| ≤ 1 y, |height| ≤ 2 cm, |weight| ≤ 3 kg.
3. **ECG fingerprint rule**: per record, median beat template (±250 ms around R, from cleanest 30 min, amplitude
   z-scored). Merge if template Pearson r ≥ 0.97 **and** demographics (if present) are not contradictory (sex
   differs or |age| > 3 → do not merge).
4. Output `results/apnea_ecg_subject_groups.json` with, per merge, which rule fired and the evidence values.

Sensitivity check: rerun H1 with **record-level groups** (each record its own group). Report both. If the
conservative grouping changes AUROC by > 0.02, say so in the README.

Note: the external validation (§5, E1) does not depend on this grouping at all — UCDDB is different people in a
different country and hospital by construction. That is the strongest evidence we have.

## 5. Evaluation protocols (all use identical features, model, hyper-parameters)

| ID | Name | Train | Test | Leaks? |
|---|---|---|---|---|
| **L1** | Random-minute 5-fold | random 80 % of all minutes of all 70 records | other 20 % | Yes — same night, neighbouring overlapping windows |
| **L2** | Official split | 35 released (`a,b,c`) | 35 `x` | Yes — some `x` are same subjects (U7) |
| **H1** | Subject-grouped 5-fold ×3 repeats | `GroupKFold` folds on derived groups, 70 records | held-out groups | No (to the extent §4 is right) |
| **E1** | External | all 70 Apnea-ECG records | 25 UCDDB records | No — different cohort |

Rules for every protocol:
- Everything fitted (feature scaler, model, isotonic calibrator, decision threshold) is fitted **only on the
  training part**. Calibrator and threshold come from **inner** grouped 5-fold out-of-fold predictions on the training part.
- Per-record feature normalisation (z-score of each feature within one night, using no labels) is applied to every
  record including test records. This is transductive but label-free; disclosed in README.
- Hyper-parameters are fixed in `configs/default.yaml` **before** running. No tuning on any test fold. (A small inner
  grid is allowed only inside training folds and only if `model.inner_grid` is set; default: off.)
- H1 repeats use seeds `seed + repeat`; fold assignment shuffles groups with that seed (`StratifiedGroupKFold` on
  record-level "has ≥ 10 % apnea minutes" if available in sklearn; else `GroupKFold` after seeded group permutation).
- For E1 the final model is trained on all Apnea-ECG records; its threshold/calibrator from grouped inner OOF.

## 6. Models compared (under H1 and E1; L1/L2 use M2 only — the point is the protocol gap)

| ID | Model | Purpose |
|---|---|---|
| B0 | Prior: P(apnea) = training prevalence, constant | Floor (AUROC 0.5) |
| B1 | CVHR rule (apdet-like): VLF (0.01–0.05 Hz) power of RR series in the 5-min window; one threshold learned on training data | Classical baseline from the field |
| M1 | Logistic regression (L2, C=1.0) on all features | Simple, explainable |
| M2 | LightGBM (fixed params in config) on all features | **Primary model** |
| M3 | Small 1D-CNN | OPTIONAL — only if Phase 1–6 finished with > 8 h left. Not part of headline. |

## 7. Metrics (clinical units stated)

Minute level (pooled over test minutes; CIs by cluster bootstrap):
- Sensitivity, specificity, accuracy at the pre-fixed threshold τ — units: proportion of minutes.
- AUROC, AUPRC; Brier score; ECE (10 equal-width bins).
- Coverage = share of minutes not abstained; all minute metrics reported **twice**: on non-abstained minutes, and on all minutes with abstained minutes scored as "negative" (worst realistic case for screening).
- Risk–coverage curve (error rate vs coverage as the SQI threshold moves) — descriptive only.

Recording level:
- Apnea-ECG: **apnea-minute index (AMI)** = apnea minutes per hour of recording, predicted vs reference. Error in
  apnea-minutes/hour (MAE, Bland-Altman). NOTE: this is **not AHI**.
- UCDDB: **AHI** in events/hour (primary endpoint, see §8).

## 8. AHI estimation (UCDDB only)

- Reference AHI_ref = (number of apnea + hypopnea events, all subtypes, excl. PB) / total sleep time (h). TST = epochs
  with stage in {REM, NREM1–4} × 30 s. Events whose start falls in Wake are still counted (lab convention unknown;
  [UNVERIFIED] — also report AHI_ref restricted to events starting in sleep as sensitivity).
- Nidra estimate: AMI_hat = (# non-abstained minutes with p ≥ τ) / (non-abstained hours).
- Mapping AMI → AHI: `AHI_hat = a · AMI_hat + b`.
  - Primary: (a, b) fitted by least squares on **Apnea-ECG** records using their reference AHI if U2 provides AHI;
    otherwise (a, b) = (1, 0) — i.e. AMI reported as the AHI estimate — and this is stated.
  - Secondary (labelled "recalibrated, leave-one-out on UCDDB"): (a, b) refit on 24 UCDDB records, applied to the 25th.
- Nidra cannot see sleep vs wake, so it divides by analysable recording time, not TST. This biases AHI_hat
  downward in people with lots of wake. We report this as a known bias, not fix it.

**Primary endpoint (E1):** mean absolute error of AHI_hat vs AHI_ref, events/hour, with 95 % bootstrap CI.
**Key secondary:** sensitivity and specificity for AHI ≥ 15 (moderate–severe); Bland-Altman bias and 95 % limits of
agreement with proportional-bias slope; 4-class severity confusion matrix (<5 normal, 5–<15 mild, 15–<30 moderate,
≥30 severe) and linear-weighted Cohen's κ; minute-level metrics from §7.

## 9. Abstention (noisy signal)

- Per-minute SQI ∈ [0, 1] = fraction of beats in that minute that pass: RR in [0.33, 2.0] s; |ΔRR|/RR < 0.30;
  beat-template correlation ≥ 0.80. Minute with < 30 detected beats → SQI = 0.
- **Abstain if SQI < 0.70.** Threshold fixed a priori, not tuned on test data.
- Record-level abstain: if > 30 % of minutes abstain, the record gets "insufficient signal" instead of an AHI. Such
  records are listed and excluded from AHI metrics **and counted** (report n excluded, never drop silently).

## 10. Uncertainty — bootstrap

- B = 2000 resamples, percentile 95 % CI, `numpy.random.default_rng(seed)`; seed = 20261204.
- Minute metrics: **cluster bootstrap** — resample subject groups (Apnea-ECG) or records (UCDDB) with replacement,
  pool all their minutes. Never resample minutes independently (that would understate CIs).
- Recording metrics: resample records.
- Leakage gap (L1 − H1 and L2 − H1): paired bootstrap over subject groups where the protocols share records; report
  the gap with CI. (For L1 and H1 all 70 records are tested, so the pairing is exact.)
- With n = 25 UCDDB records, CIs will be wide. Report them anyway; that is the honest result.

## 11. Pre-registered success / failure criteria

These are our own bars for "useful as a screening aid", not a regulatory standard.
- **Minute level useful**: H1 M2 AUROC 95 % CI lower bound ≥ 0.80.
- **Screening useful**: E1 sensitivity for AHI ≥ 15 point estimate ≥ 0.85 with specificity ≥ 0.50.
- **Calibrated**: H1 ECE ≤ 0.05.
- **Beats the classical baseline**: H1 M2 − B1 AUROC gap CI excludes 0.
Each is reported as MET / NOT MET in the README, whatever the outcome.

Case-level failures (listed in `results/failures.json` and shown in the demo):
- F1 severity class crosses the AHI-15 boundary (false reassurance or false alarm);
- F2 |AHI_hat − AHI_ref| > 15 events/h;
- F3 record abstained (> 30 % minutes noisy);
- F4 (Apnea-ECG) per-record minute accuracy < 0.60 under H1.
Every F1 false-negative (reference ≥ 15, predicted < 15) is a potential harm and gets a one-line explanation.

## 12. What we will NOT claim

- Not a diagnosis; not a replacement for PSG or a home sleep test. Screening/triage aid only.
- No AHI claim on Apnea-ECG (it has per-minute labels only).
- No claim about wearables, PPG, smartwatches, children, pregnancy, arrhythmias/pacemakers, or populations unlike
  the two cohorts (German and Irish adult sleep-clinic referrals, mostly male, suspected sleep-disordered breathing
  → spectrum bias: prevalence far above the general population, so PPV in the community will be lower).
- No obstructive-vs-central distinction.
- No novelty claim for the task; novelty is only in the side-by-side honest evaluation.
- No claim that a specific published paper is wrong; the leakage numbers are about *our* pipeline under each protocol.
- Comparisons with literature numbers are qualitative (different features, splits, preprocessing).

## 13. Reproducibility

- One command: `python -m nidra.run_all --config configs/default.yaml`.
- Every result JSON carries the provenance envelope (docs/DATA_CONTRACT.md §1): dataset, `data_source`
  (`physionet` | `synthetic`), git commit + dirty flag, seed, config SHA-256, package versions, UTC time.
- The report generator refuses to print headline numbers from any file whose `data_source` ≠ `physionet`.
- Data integrity: downloads checked against PhysioNet `SHA256SUMS.txt`.

## Deviations

Implementation deviations (Sonnet coder, 2026-12-03; none changes a pre-registered rule, all are choices the
skeleton left open or technical substitutions):
- D-1 EDF reading: the in-house minimal EDF reader is used for UCDDB instead of trying `wfdb` first (wfdb's
  `read_edf` is a converter that writes files and may resample channels). Verified only on synthetic EDF.
- D-2 M1 (logistic) clips per-record z-scores to +-10 before scaling (outlier guard; M2/B1 unaffected).
- D-3 `ahi.min_record_hours` (config, 2.0 h) also marks a UCDDB record `insufficient_signal` (status_reason
  `too_short`), in addition to the >30 % abstain rule of section 9.
- D-4 AMI->AHI mapping on Apnea-ECG uses held-out (H1 repeat 0) AMI estimates against `ahi_doc` if present.
- D-5 Template fingerprint: two-pass median (clean-RR beats, then the better-correlating half). The pairwise
  template r distribution is written to apnea_ecg_subject_groups.json (diagnostics) because QRS-dominated
  templates may exceed r = 0.97 for unrelated people; if the largest merged group is > 30 % of records the run
  logs a warning. The 0.97 threshold itself is unchanged.
- D-6 `data_verification.json` envelope says `synthetic` unless both PhysioNet roots are stamped.
- D-7 Synthetic `additional-information.txt` layout and `_respevt/_stage` layouts are assumptions (U2, U5, U6).
- D-8 (2026-12-03, before any real model run; real-data U7 result) Subject grouping: the ECG-template rule
  (r >= 0.97) is DISABLED (template_r = 1.01). On real data the within-suspected-subject template r ranged
  0.50-0.996 while unrelated pairs had a median r of 0.87, so r does not separate same-subject pairs. Grouping now
  uses (a) the literature group {x07,a05,a10,a20} (a20's template r to x07 is only 0.50; kept as conservative merge
  because its age/sex/height/weight are identical) and (b) EXACT equality of age, sex, height and weight
  (tolerances 0). Both are inferences, not ground truth. Sensitivity with every record its own group is reported.
- D-9 PhysioNet lists x01-x35.apn on the project page but omits them from SHA256SUMS.txt; they are fetched
  without a published checksum, hashes recorded in data/apnea-ecg/UNLISTED_SHA256.txt and bound into the stamp.
- D-10 UCDDB RECORDS lists file names, not ids; parsers reduce to ids. U1-U6 PASS on real data; U7 FAILS as worded
  (templates do not agree) and is handled by D-8.
