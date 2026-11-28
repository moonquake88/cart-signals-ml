"""Shared raw-data loader, locked split and fold-local feature preprocessing."""
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "online_shoppers_intention.csv"
MANIFEST = ROOT / "data" / "split_manifest.csv"
CSV_HASH = "b3055ee355f59134d851d32641183cb4a8b45def7124d2f50442a042f358e0d9"
SEED = 5001
COUNTS = ["Administrative", "Informational", "ProductRelated"]
DURATIONS = [f"{col}_Duration" for col in COUNTS]
ANALYTICS = ["BounceRates", "ExitRates", "PageValues"]
CATEGORICAL = ["Month", "OperatingSystems", "Browser", "Region", "TrafficType",
               "VisitorType", "Weekend"]
NUMERIC = [*COUNTS, *DURATIONS, *ANALYTICS, "SpecialDay"]
DERIVED = ["TotalPages", "TimePerPage"]
EXCLUDE = {"primary": ["PageValues"], "with_pagevalues": [],
           "without_analytics": ANALYTICS}


def read_source():
    if sha256(RAW.read_bytes()).hexdigest() != CSV_HASH:
        raise ValueError("The raw CSV differs from the archived UCI source. Check the file before using row IDs.")
    df = pd.read_csv(RAW)
    if set(df) != set(NUMERIC + CATEGORICAL + ["Revenue"]):
        raise ValueError("Unexpected input schema")
    if df["Revenue"].dtype != bool or df["Weekend"].dtype != bool:
        raise ValueError("Expected TRUE/FALSE in Revenue and Weekend")
    df.index = pd.RangeIndex(1, len(df) + 1, name="session_id")
    df["Revenue"] = df["Revenue"].astype("int8")
    return df


def build_manifest(df):
    train_ids, _ = train_test_split(df.index, test_size=0.20, stratify=df["Revenue"],
                                    random_state=SEED)
    train = df.loc[sorted(train_ids)]
    manifest = pd.DataFrame({"split": "test", "cv_fold": pd.NA}, index=df.index)
    manifest["cv_fold"] = manifest["cv_fold"].astype("Int64")
    manifest.loc[train.index, "split"] = "train"
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for fold, (_, valid) in enumerate(folds.split(train, train["Revenue"]), start=1):
        manifest.loc[train.index[valid], "cv_fold"] = fold
    return manifest


def read_manifest(df):
    manifest = pd.read_csv(MANIFEST, index_col="session_id", dtype={"cv_fold": "Int64"})
    if not manifest.index.equals(df.index) or not manifest["split"].isin(["train", "test"]).all():
        raise ValueError("Invalid session assignments")
    train = manifest["split"].eq("train")
    if (not manifest.loc[train, "cv_fold"].isin(range(1, 6)).all()
            or manifest.loc[~train, "cv_fold"].notna().any()):
        raise ValueError("Invalid training-fold assignments")
    return manifest


def load_training():
    """Return raw X, 0/1 y, and five (fit, validation) positional index pairs."""
    df = read_source()
    manifest = read_manifest(df)
    folds = manifest.loc[manifest["split"].eq("train"), "cv_fold"].to_numpy(dtype=int)
    train = df.loc[manifest.index[manifest["split"].eq("train")]]
    cv = [(np.flatnonzero(folds != k), np.flatnonzero(folds == k)) for k in range(1, 6)]
    return train.drop(columns="Revenue"), train["Revenue"], cv


def load_holdout():
    """For the evaluation team once model settings are frozen."""
    df = read_source()
    manifest = read_manifest(df)
    test = df.loc[manifest["split"].eq("test")]
    return test.drop(columns="Revenue"), test["Revenue"]


def add_features(X):
    """Derive only within-session quantities. No estimated parameters."""
    X = X.copy()
    X["TotalPages"] = X[COUNTS].sum(axis=1)
    X["TimePerPage"] = X[DURATIONS].sum(axis=1).div(X["TotalPages"].replace(0, np.nan)).fillna(0.0)
    return X


def _derived_names(transformer, input_features):
    return np.asarray([*input_features, *DERIVED], dtype=object)


def make_preprocessor(model="logistic", spec="primary"):
    """Use inside an estimator Pipeline so each fit sees only its training fold."""
    if model not in {"logistic", "forest"} or spec not in EXCLUDE:
        raise ValueError(f"Unknown model or feature specification: {model!r}, {spec!r}")
    numeric = [name for name in NUMERIC + DERIVED if name not in EXCLUDE[spec]]
    columns = ColumnTransformer([
        ("numeric", StandardScaler() if model == "logistic" else "passthrough", numeric),
        ("category", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False),
         CATEGORICAL),
    ], remainder="drop", verbose_feature_names_out=False)
    return Pipeline([("derive", FunctionTransformer(add_features, validate=False,
                                                    feature_names_out=_derived_names)),
                     ("columns", columns)])
