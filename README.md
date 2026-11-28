# Cart Signals - Statistical Machine Learning Group Project

Online shopping purchase prediction using the UCI Online Shoppers Purchasing Intention Dataset (12,330 sessions total; 9,864 training sessions with 1,526 purchases / 15.47% base rate, and 2,466 held-out test sessions with 382 purchases, split with seed 5001).

## Team Structure and Directory Guide

| Folder | Role / Focus | Key Files & Artifacts |
|---|---|---|
| Person_1/ | Data audit, training EDA, split manifest and shared fold-safe preprocessing | preprocessing.py, run_analysis.py, requirements.txt, README.md, data/, results/ |
| Person_2/ | Modeling pipeline, regularization/comparison and presentation brief | preprocessing.py, run_models.py, make_brief.py, requirements.txt, README.md, Slide-5-Script.md |
| Person_3/ | Feature screening / model exploration | preprocessing.py, run_person3.py, requirements.txt, Results/ |
| Person_4/ | Held-out test evaluation, calibration and 2,000x paired bootstrap CI | run_person4.ipynb, Results/ (test_metrics.csv, bootstrap_ci_ap.csv, test_predictions.csv, calibration_curves.png, bootstrap_ap_diff.png, run_metadata.json) |
| Person_5/ | Additional experiments / follow-up analysis | run_person5.py, requirements.txt, Results/ |

## Workflow Overview

1. Data Audit and Preprocessing (Person_1):
   - Audit the 12,330 raw sessions and create a deterministic 80/20 train/test split and 5-fold stratified cross-validation manifest (seed 5001).
   - Provide fold-safe preprocessing where encoding and scaling are fit inside each training fold; PageValues is excluded from the primary feature set.

2. Model Training and Selection (Person_2, Person_3, Person_5):
   - Train and compare the prior baseline, regularized linear/logistic models (such as Ridge / Screened Ridge), and random forest using mean validation Average Precision (AP).

3. Held-Out Evaluation and Statistical Inference (Person_4):
   - Evaluate the selected models on the unseen 2,466 held-out test sessions using AP, ROC-AUC, Brier score, and calibration curves.
   - Run a 2,000-resample paired bootstrap on the test set to obtain AP differences, 95% confidence intervals, and p-values.

## Summary of Held-Out Test Results (2,466 Sessions)

- Random Forest leads across metrics on the held-out test set: test AP = 0.3692 (vs. 0.3177 for Screened Ridge and 0.1549 for the prior baseline, roughly 2.38x baseline AP), ROC-AUC = 0.7833, and Brier score = 0.1133.
- 2,000x paired bootstrap on test AP: Random Forest improves AP by +0.0527 over Screened Ridge (95% CI: 0.0233 to 0.0812, p = 0.001) and +0.2176 over the prior baseline (95% CI: 0.1793 to 0.2618, p < 0.001).

## Reproducibility

```bash
python -m pip install -r Person_1/requirements.txt
python Person_1/run_analysis.py
