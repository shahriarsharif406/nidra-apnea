# Nidra — honest sleep-apnea screening from one ECG lead

> Research prototype for screening/triage. **Not a diagnosis and not a medical device.**

**Live demo:** https://shahriarsharif406.github.io/nidra-apnea/ · **Video:** https://youtu.be/iEhj1wDzBfQ · **Protocol frozen at commit:** `013e953` (deviations D-1…D-10 listed in `EVAL_PROTOCOL.md`) · **Results from commit:** `3af08b0`

## What it does
Sleep apnea affects an estimated 936 million adults aged 30–69 (Benjafield et al., Lancet Respir Med 2019),
and most are undiagnosed because a sleep-lab test is expensive and slow. Nidra reads **one overnight ECG lead**,
marks each minute as apnea or normal with a calibrated probability, says "I don't know" when the signal is too
noisy, and estimates the apnea-hypopnea index (AHI, events/hour).

Its main point is **honest measurement**: many published Apnea-ECG results test on the same people they
trained on. Nidra reports the same model under leaky and subject-independent evaluation side by side, then
tests it on a different hospital's patients (UCDDB) against full sleep-lab scoring.

![Leaky vs honest evaluation](results/figures/leakage_gap.png)

**Headline:** the same model scores AUROC 0.92 when minutes from the same people are in training and test, and 0.83 when whole people are held out. About 0.09 of the apparent skill (95% CI 0.06–0.12) comes from leakage.

## How it works (short)
1 ECG lead → filter, resample to 100 Hz → R-peaks → heart-rate variability, cyclic heart-rate variation, and
ECG-derived breathing features per minute → LightGBM → isotonic calibration → abstain on noisy minutes →
apnea minutes per hour → AHI estimate. Details: `ARCHITECTURE.md`.

## How to run
```bash
pip install -r requirements.txt && pip install -e .   # Python 3.13 tested; CPU only; exact versions in requirements.lock
python scripts/download_data.py --dataset all   # ~1.2 GB from physionet.org, SHA-256 verified
python scripts/verify_data.py --config configs/default.yaml
python -m nidra.run_all --config configs/default.yaml   # ≈ 20 min on a 2-core CPU; writes results/ + demo/data/
pytest -q                                 # unit tests (synthetic data only)
python -m nidra.run_all --config configs/smoke.yaml     # 2-min synthetic smoke run (produces NO results)
```
Score your own recording (research use; the model file is written by the run and is not committed): `python -m nidra.predict --model results/models/final_M2.joblib --wfdb <path>`.
Config: `configs/default.yaml` (all settings fixed before testing). Seed: 20261204.

## Evaluation
Protocol: `EVAL_PROTOCOL.md` (frozen before data were loaded; deviations listed there).
Every number below is copied from `results/REPORT.md` (95% cluster-bootstrap CIs; clusters = subject groups; seed 20261204).

**1. Leaky vs honest (Apnea-ECG, 70 nights, 34,271 labelled minutes, 32 inferred subject groups)**

| Protocol | Leaks people? | AUROC | Accuracy | Sensitivity | Specificity |
|---|---|---|---|---|---|
| L1 random minutes | yes | 0.92 (0.90–0.93) | 0.83 (0.82–0.85) | 0.85 (0.81–0.88) | 0.82 (0.81–0.84) |
| L2 official split | yes (shared subjects) | 0.84 (0.82–0.86) | 0.76 (0.74–0.78) | 0.75 (0.71–0.79) | 0.77 (0.74–0.81) |
| **H1 subject-grouped** | no | **0.83 (0.79–0.86)** | 0.75 (0.72–0.78) | 0.77 (0.70–0.82) | 0.74 (0.72–0.77) |
| H1 record-level groups (sensitivity) | partly | 0.86 (0.83–0.88) | 0.78 (0.75–0.80) | 0.78 (0.72–0.83) | 0.77 (0.75–0.80) |

Gap L1 − H1: AUROC 0.09 (0.06–0.12). Gap L2 − H1: AUROC 0.01 (−0.02–0.03): the official split, despite shared people, is close to our grouped split on this model; the large inflation comes from random-minute splitting. Its specificity is 0.03 higher (0.01–0.06).
Baselines under H1 (AUROC): prior 0.38, classical CVHR rule 0.63 (0.56–0.70), logistic regression 0.67 (0.61–0.73), **LightGBM 0.83 (0.79–0.86)**; LightGBM beats the classical rule by 0.20 (0.14–0.26).

**2. External validation (UCDDB, 25 full sleep studies, different hospital/country)** — primary endpoint
AHI mean absolute error **15.8 events/h (10.7–21.5)**. Bland-Altman bias +8.3 (0.9–16.1), limits of agreement −31.7 to +48.3 events/h. For AHI ≥ 15: sensitivity 0.93 (0.77–1.00) but **specificity only 0.27 (0.00–0.57)**. Severity agreement: linear-weighted κ 0.29 (0.06–0.54), exact class agreement 0.44. Records with insufficient signal: 0 of 25. Minute-level on UCDDB: AUROC 0.72 (0.68–0.76).

**3. Calibration & abstention**: ECE 0.026 (0.022–0.100) under H1; 95.6% of minutes are scored, the rest abstained for low signal quality. On UCDDB minutes ECE is 0.131 (0.079–0.185): calibration did not carry over to the new hospital.

**Pre-registered bars** (ours, not regulatory): C1 H1 AUROC lower bound ≥ 0.80 — **NOT MET** (0.788). C2 sensitivity ≥ 0.85 with specificity ≥ 0.5 at AHI ≥ 15 — **NOT MET** (0.93 / 0.27). C3 ECE ≤ 0.05 — MET (0.026). C4 beats classical rule, CI excludes 0 — MET (0.20).

**Data checks:** facts we could not verify before data access (`EVAL_PROTOCOL.md` U1–U7): U1–U6 held; U7 (that same-person ECG templates agree) failed, so we dropped the template rule and group by identical age/sex/height/weight (D-8). Subject groups are inferred, not ground truth.

## Who benefits, and who could be harmed
- Benefits: adults with suspected sleep apnea where sleep labs are scarce or costly — a cheap ECG night could
  help decide who needs a full test first.
- Harmed by a **false negative**: a person with moderate/severe apnea told "low risk" may skip a real test
  (false reassurance) — linked to cardiovascular risk and drowsy driving. We list every such case.
- Harmed by a **false positive**: unnecessary worry and cost of a sleep study.
- Harmed by misuse: treating the AHI estimate as a diagnosis, or using it on people unlike the test cohorts.
On UCDDB there was **1 false reassurance** (ucddb013: reference AHI 15.8, estimated 9.9, just under the cut-off); the other 8 severity-class errors at the 15 boundary were false alarms. Per-night notes: `results/failure_notes.yaml` (causes were not investigated).

## Limitations
- Small: 70 nights (≈ 32 people by our grouping) for development, 25 for external testing → wide confidence intervals.
- Both cohorts are adult sleep-clinic referrals (Germany, Ireland), mostly men; prevalence is far higher than
  in the general population, so real-world positive predictive value will be lower.
- Apnea-ECG has minute labels only — no AHI is claimed on it.
- Subject identities in Apnea-ECG are not published; our grouping is inferred (EVAL_PROTOCOL §4).
- ECG cannot see sleep vs wake, so the estimate divides by recording time, not sleep time.
- Cannot tell obstructive from central apnea. Not tested on wearables, children, arrhythmias or pacemakers.
- On UCDDB the model over-calls: bias +8.3 events/h and specificity 0.27 at AHI ≥ 15 (only 3 of 11 nights with reference AHI < 15 were cleared): it can at most flag nights for further testing, and it cannot be used to reassure.
- AHI mapping (AMI→AHI) was fitted on Apnea-ECG documentation values, not UCDDB; 25 nights give wide CIs.
- The headline CI is bootstrapped on the first of 3 repeats (identical across repeats here because fold assignment is deterministic).
- `git_dirty=true` in output envelopes only reflects untracked output files created during the run; code was committed at `3af08b0` before it.

## With another month
More external cohorts (SHHS via NSRR application), event-level model, wearable-ECG pilot, sleep/wake
from ECG to use sleep time, prospective comparison with home sleep tests.

## Attribution
- Data: PhysioNet Apnea-ECG Database — Penzel T, Moody GB, Mark RG, Goldberger AL, Peter JH. "The Apnea-ECG
  Database." Computers in Cardiology 2000;27:255-258. ODC-By 1.0.
- Data: St. Vincent's University Hospital / University College Dublin Sleep Apnea Database (UCDDB), PhysioNet.
  Open Data Commons Attribution License v1.0; database DOI 10.13026/C26C7D (published 2007; 25 adults, 21 male).
- PhysioNet platform citation: Pollard T et al., Nature Health 2026, doi:10.1038/s44360-026-00096-z.
- PhysioNet: Goldberger AL et al. Circulation 2000;101(23):e215–e220.
- Libraries: NumPy, SciPy, scikit-learn, pandas, LightGBM, NeuroKit2, WFDB-Python, Matplotlib, Three.js.
- Prior work this builds on (not copied): PhysioNet apdet (CVHR detector); subject-overlap observation in the
  Apnea-ECG split — Sensors 2022, PMC8777653.
- Design: Fonts (Fraunces, Space Grotesk, JetBrains Mono — OFL).

## AI-use disclosure
Claude (Anthropic) was used to research the hackathon, plan the architecture and evaluation protocol, write and test the code and the demo site, run the experiments, and draft this documentation, including the failure-case notes. The author directed the project and is responsible for it. Numbers in this README are copied from files produced by the code in this repo.

## Licence
MIT (see `LICENSE`). Data keep their own licences (ODC-By 1.0).
