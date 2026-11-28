"""Person 5 — feature interpretation and leakage/robustness checks.

Produces (in ./Results):
  1. Grouped permutation importance of the locked random forest,
     computed OUT-OF-FOLD on the same 5 stratified folds used for model
     selection. Each feature group is permuted as a whole, 10 shuffles
     per fold. The held-out test set is never touched.
  2. Group-level |standardized coefficient| sums from Person 2's
     screened ridge / ridge full-train coefficients (secondary view).
  3. Leakage & robustness comparison across Person 2's three
     specifications (primary / with PageValues / without analytics).

Expected sibling folders (same parent directory as this script):
  Person_3/          preprocessing.py, Results/rf_primary.joblib
  Cart-Signals-B/    data/, results/{primary,with_pagevalues,without_analytics}/
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "Person_3"))
import preprocessing  # noqa: E402
from preprocessing import load_training, SEED  # noqa: E402

# preprocessing.py looks for data/ next to itself; fall back to the
# shared data folder in Cart-Signals-B when Person_3 has no local copy.
if not preprocessing.RAW.exists():
    shared = HERE.parent / "Cart-Signals-B" / "data"
    preprocessing.RAW = shared / "online_shoppers_intention.csv"
    preprocessing.MANIFEST = shared / "split_manifest.csv"

REPS = 10  # permutation shuffles per fold per group
OUT = HERE / "Results"
if not OUT.exists():
    OUT.mkdir(parents=True)

groups = {
    "Page engagement": [
        "Administrative", "Informational", "ProductRelated",
        "Administrative_Duration", "Informational_Duration",
        "ProductRelated_Duration",
    ],
    "Analytics rates": ["BounceRates", "ExitRates"],
    "Calendar context": ["Month", "SpecialDay", "Weekend"],
    "Visitor & traffic": [
        "VisitorType", "TrafficType", "OperatingSystems", "Browser", "Region",
    ],
}


def grouped_permutation_importance():
    X, y, cv = load_training()
    pipe = joblib.load(HERE.parent / "Person_3" / "Results" / "rf_primary.joblib")

    covered = [c for g in groups.values() for c in g]
    assert set(covered) | {"PageValues"} == set(X.columns), set(X.columns) ^ set(covered)

    rng = np.random.RandomState(SEED)
    rows = []
    for k, (tr, va) in enumerate(cv, start=1):
        m = clone(pipe).fit(X.iloc[tr], y.iloc[tr])
        base = average_precision_score(y.iloc[va], m.predict_proba(X.iloc[va])[:, 1])
        for gname, cols in groups.items():
            drops = []
            for _ in range(REPS):
                Xp = X.iloc[va].copy()
                Xp[cols] = Xp[cols].to_numpy()[rng.permutation(len(va))]
                pp = m.predict_proba(Xp)[:, 1]
                drops.append(base - average_precision_score(y.iloc[va], pp))
            rows.append({"fold": k, "group": gname, "baseline_ap": base,
                         "mean_ap_drop": float(np.mean(drops)),
                         "sd_ap_drop": float(np.std(drops))})
        print(f"fold {k}: baseline AP {base:.4f}", flush=True)

    by_fold = pd.DataFrame(rows)
    by_fold.to_csv(OUT / "permutation_by_fold.csv", index=False)

    summary = (by_fold.groupby("group")
               .agg(mean_ap_drop=("mean_ap_drop", "mean"),
                    sd=("mean_ap_drop", "std"),
                    baseline=("baseline_ap", "mean"))
               .sort_values("mean_ap_drop", ascending=False))
    summary.to_csv(OUT / "permutation_summary.csv")
    print(summary.round(4).to_string())


def group_coefficient_sums():
    coef = pd.read_csv(HERE.parent / "Cart-Signals-B" / "results" / "primary"
                       / "full_train_coefficients.csv")

    def grp(f):
        if f in groups["Page engagement"]:
            return "Page engagement"
        if f in groups["Analytics rates"]:
            return "Analytics rates"
        if f.startswith("Month") or f in ("SpecialDay", "Weekend"):
            return "Calendar context"
        return "Visitor & traffic"

    coef["group"] = coef["feature"].map(grp)
    piv = coef.pivot_table(index="group", columns="model", values="coefficient",
                           aggfunc=lambda s: float(np.abs(s).sum()))
    piv.to_csv(OUT / "group_coef_sums.csv")
    print("\nGroup |coef| sums (standardized):")
    print(piv.round(3).to_string())


def leakage_robustness_table():
    specs = ["primary", "with_pagevalues", "without_analytics"]
    frames = []
    for spec in specs:
        df = pd.read_csv(HERE.parent / "Cart-Signals-B" / "results" / spec
                         / "cv_summary.csv")
        df.insert(0, "spec", spec)
        frames.append(df)
    pd.concat(frames, ignore_index=True).to_csv(
        OUT / "leakage_robustness_comparison.csv", index=False)


if __name__ == "__main__":
    grouped_permutation_importance()
    group_coefficient_sums()
    leakage_robustness_table()
