# Tabular model card — hypothyroidism risk demo

Research demo only. Not a medical device, not for clinical decisions, and not
validated on any modern or external patient population.

## Data

- Garavan Institute hypothyroid dataset (UCI), as distributed on OpenML
  (`hypothyroid`, version 1). The training CSV (`data/hypothyroid.csv`) is
  gitignored; `src/evaluate_tabular.py` falls back to OpenML and maps it to
  the repo's 28 feature columns (TBG dropped).
- n = 3,772 rows; 291 hypothyroid (7.7% prevalence), 3,481 negative.
- 61 exact duplicate rows; 94 rows share identical features; no identical
  feature group has conflicting labels. Duplicates were **not** removed
  before cross-validation in the credibility run, so fold scores may be
  slightly optimistic; training (`src/train.py`) does deduplicate.
- Positive class in evaluation is hypothyroid. Training encodes
  `binaryClass` "P" (negative) as 1, so class 0 is the diagnosis; the API
  maps this explicitly.

## Evaluation (2026-12-27 credibility pack)

Stratified 5-fold CV, shuffle, `random_state=42`, imputation/scaling/
one-hot encoding fitted inside each training fold only. Reproduce:
`python src/evaluate_tabular.py` → `docs/results/tabular_credibility.json`.

| Model | OOF ROC-AUC | Balanced acc. | Sensitivity @0.5 | Specificity @0.5 | Brier | ECE (10-bin) |
|---|---|---|---|---|---|---|
| RandomForest | 0.9996 | 0.9948 ± 0.0065 | 0.993 | 0.997 | 0.0058 | 0.021 |
| XGBoost | 0.9983 | 0.9884 ± 0.0126 | 0.979 | 0.997 | 0.0037 | 0.003 |
| LogisticRegression | 0.9842 | 0.7527 ± 0.0417 | 0.509 | 0.997 | 0.0286 | 0.037 |

## Leakage / separability findings

RandomForest out-of-fold AUC by feature set: all features 0.9996;
no TSH 0.847; no FTI 0.9994; no TSH and no FTI 0.834; labs only
(TSH/T3/TT4/T4U/FTI) 0.9925; no clinician-suspicion/treatment flags or
referral source 0.9942; no labs 0.6344. TSH carries ~60% of RandomForest
feature importance, then FTI (~10%) and TT4 (~8%).

Interpretation: preprocessing leakage is not the explanation (pipeline is
fold-contained), and referral/treatment flags are not driving the score.
The dataset is separable mainly through TSH, which is itself part of the
clinical definition of hypothyroidism — so a near-perfect AUC here mostly
shows the model recovers the labelling rule on historical data. It does
not show the model would perform on new patients, other labs, or other
decades. Legacy `src/preprocessing.py` / `pipelines/preprocessing.py` fit
statistics on the full dataset before splitting; they are deprecated and
unused by training/API, and now carry a warning.

## Calibration and thresholds

Out-of-fold calibration: XGBoost is best calibrated (ECE 0.003, Brier
0.0037), RandomForest is mildly over-confident in mid-range bins
(ECE 0.021), LogisticRegression is worst (ECE 0.037) and its 0.5 threshold
gives sensitivity 0.509 — balanced accuracy peaks near threshold 0.1
(0.936). The demo therefore keeps the "uncalibrated model score" wording
and a 0.5 threshold for the tree models; LogisticRegression output at 0.5
should not be read as ruling anything out. Full calibration bins and
threshold tables are in `docs/results/tabular_credibility.json`.

## Limitations

- Historical, single-source dataset; no external validation for tabular models.
- Duplicate rows retained in CV; prevalence (7.7%) may not match any real setting.
- Scores are not calibrated probabilities of disease and must not be used
  for diagnosis, triage, or treatment decisions.
- Synthetic/demo inputs only in the live demo; do not enter real patient data.
