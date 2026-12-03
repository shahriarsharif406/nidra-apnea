# Nidra — honest sleep-apnea screening from one ECG lead

> Research prototype for screening/triage. **Not a diagnosis and not a medical device.**

**Live demo:** TODO(link — GitHub Pages) · **Video:** TODO(YouTube link) · **Protocol frozen at commit:** TODO(hash)

## What it does
Sleep apnea affects an estimated 936 million adults aged 30–69 (Benjafield et al., Lancet Respir Med 2019),
and most are undiagnosed because a sleep-lab test is expensive and slow. Nidra reads **one overnight ECG lead**,
marks each minute as apnea or normal with a calibrated probability, says "I don't know" when the signal is too
noisy, and estimates the apnea-hypopnea index (AHI, events/hour).

Its main point is **honest measurement**: many published Apnea-ECG results test on the same people they
trained on. Nidra reports the same model under leaky and subject-independent evaluation side by side, then
tests it on a different hospital's patients (UCDDB) against full sleep-lab scoring.

TODO: one figure — results/figures/leakage_gap.png

## How it works (short)
1 ECG lead → filter, resample to 100 Hz → R-peaks → heart-rate variability, cyclic heart-rate variation, and
ECG-derived breathing features per minute → LightGBM → isotonic calibration → abstain on noisy minutes →
apnea minutes per hour → AHI estimate. Details: `ARCHITECTURE.md`.

## How to run
```bash
pip install -r requirements.txt          # Python 3.11+ ; CPU only
python scripts/download_data.py --dataset all   # ~ TODO MB from physionet.org, SHA-256 verified
python scripts/verify_data.py --config configs/default.yaml
python -m nidra.run_all --config configs/default.yaml   # TODO(min) on a laptop CPU; writes results/ + demo/data/
pytest -q                                 # unit tests (synthetic data only)
python -m nidra.run_all --config configs/smoke.yaml     # 2-min synthetic smoke run (produces NO results)
```
Score your own recording (research use): `python -m nidra.predict --model results/models/final_M2.joblib --wfdb <path>`.
Config: `configs/default.yaml` (all settings fixed before testing). Seed: 20261204.

## Evaluation
Protocol: `EVAL_PROTOCOL.md` (frozen before data were loaded; deviations listed there).
TODO: copy tables from results/REPORT.md — every number with its 95 % CI.

**1. Leaky vs honest (Apnea-ECG, 70 nights, per-minute labels)**

| Protocol | Leaks people? | AUROC | Accuracy | Sensitivity | Specificity |
|---|---|---|---|---|---|
| L1 random minutes | yes | TODO | | | |
| L2 official split | yes (shared subjects) | TODO | | | |
| H1 subject-grouped | no | TODO | | | |

Gap L1 − H1: TODO. Baselines under H1 (prior, classical CVHR rule, logistic regression): TODO.

**2. External validation (UCDDB, 25 full sleep studies, different hospital/country)** — primary endpoint
AHI mean absolute error: TODO events/h (CI). Bland-Altman bias / limits: TODO. Sensitivity / specificity for
AHI ≥ 15: TODO. Severity agreement (κ): TODO. Records with insufficient signal: TODO.

**3. Calibration & abstention**: ECE TODO; coverage TODO %.

**Pre-registered bars** (ours, not regulatory): TODO MET / NOT MET for each of the four criteria.

## Who benefits, and who could be harmed
- Benefits: adults with suspected sleep apnea where sleep labs are scarce or costly — a cheap ECG night could
  help decide who needs a full test first.
- Harmed by a **false negative**: a person with moderate/severe apnea told "low risk" may skip a real test
  (false reassurance) — linked to cardiovascular risk and drowsy driving. We list every such case.
- Harmed by a **false positive**: unnecessary worry and cost of a sleep study.
- Harmed by misuse: treating the AHI estimate as a diagnosis, or using it on people unlike the test cohorts.
TODO: number of false-reassurance cases on UCDDB and what they had in common.

## Limitations
- Small: 70 nights (≈ TODO people) for development, 25 for external testing → wide confidence intervals.
- Both cohorts are adult sleep-clinic referrals (Germany, Ireland), mostly men; prevalence is far higher than
  in the general population, so real-world positive predictive value will be lower.
- Apnea-ECG has minute labels only — no AHI is claimed on it.
- Subject identities in Apnea-ECG are not published; our grouping is inferred (EVAL_PROTOCOL §4).
- ECG cannot see sleep vs wake, so the estimate divides by recording time, not sleep time.
- Cannot tell obstructive from central apnea. Not tested on wearables, children, arrhythmias or pacemakers.
- TODO: anything the results revealed.

## With another month
TODO: e.g. more external cohorts (SHHS via NSRR application), event-level model, wearable-ECG pilot, sleep/wake
from ECG to use sleep time, prospective comparison with home sleep tests.

## Attribution
- Data: PhysioNet Apnea-ECG Database — Penzel T, Moody GB, Mark RG, Goldberger AL, Peter JH. "The Apnea-ECG
  Database." Computers in Cardiology 2000;27:255-258. ODC-By 1.0.
- Data: St. Vincent's University Hospital / University College Dublin Sleep Apnea Database (UCDDB), PhysioNet.
  TODO: exact citation + licence from the project page.
- PhysioNet: Goldberger AL et al. Circulation 2000;101(23):e215–e220.
- Libraries: NumPy, SciPy, scikit-learn, pandas, LightGBM, NeuroKit2, WFDB-Python, Matplotlib, Three.js.
- Prior work this builds on (not copied): PhysioNet apdet (CVHR detector); subject-overlap observation in the
  Apnea-ECG split — Sensors 2022, PMC8777653.
- Design: TODO fonts (Fraunces, Space Grotesk, JetBrains Mono — OFL).

## AI-use disclosure
AI-use: TODO — e.g. "Claude (Anthropic) was used to plan the architecture and evaluation protocol, write and
test code, and draft documentation; the author reviewed, ran and can explain every part."

## Licence
TODO (MIT suggested).
