"""Fit the Cart Signals logistic models using Member A's locked training folds."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Memory
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_selection import SelectFromModel
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from preprocessing import ROOT, SEED, EXCLUDE, load_training, make_preprocessor


C_GRID = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1., 3., 10., 30., 100.]
SCREEN_GRID = C_GRID[2:]
EPS = 1e-8
MODEL_NAMES = ["Baseline", "Logistic", "Ridge", "Lasso", "Screened Ridge"]


def logistic(penalty, c=1.0):
    if penalty == "l1":
        return LogisticRegression(penalty="l1", C=c, solver="liblinear",
                                  intercept_scaling=10, random_state=SEED,
                                  tol=1e-6, max_iter=10000)
    return LogisticRegression(penalty=penalty, C=c, solver="lbfgs",
                              tol=1e-8, max_iter=10000)


def make_model(name, spec, params=None):
    """Rebuild a model from the settings in results/selected_models.json."""
    if name == "Baseline":
        return DummyClassifier(strategy="prior")
    steps = [("prep", make_preprocessor(model="logistic", spec=spec))]
    if name == "Screened Ridge":
        steps.append(("screen", SelectFromModel(logistic("l1"), threshold=EPS)))
    penalty = {"Logistic": None, "Ridge": "l2", "Lasso": "l1", "Screened Ridge": "l2"}[name]
    steps.append(("model", logistic(penalty)))
    return Pipeline(steps).set_params(**(params or {}))


def get_coefficients(model):
    names = model.named_steps["prep"].get_feature_names_out()
    if "screen" in model.named_steps:
        names = names[model.named_steps["screen"].get_support()]
    return pd.Series(model.named_steps["model"].coef_[0], index=names, name="coefficient")


def fit_models(X, y, cv, spec, output, cache):
    grids = [{}, {}, {"model__C": C_GRID}, {"model__C": C_GRID},
             {"screen__estimator__C": SCREEN_GRID, "model__C": C_GRID}]
    summary, candidates, oof, selections, retention, coefficients = [], [], [], [], [], []
    fitted, settings = {}, {}
    for name, grid in zip(MODEL_NAMES, grids):
        start = perf_counter()
        estimator = make_model(name, spec)
        if isinstance(estimator, Pipeline):
            estimator.memory = cache
        search = GridSearchCV(estimator, grid, cv=cv, scoring="average_precision",
                              error_score="raise")
        search.fit(X, y)
        elapsed = perf_counter() - start
        fitted[name] = search.best_estimator_
        settings[name] = search.best_params_
        keep = ["params", "mean_test_score", "std_test_score", "rank_test_score",
                "mean_fit_time", *[f"split{k}_test_score" for k in range(len(cv))]]
        result = pd.DataFrame(search.cv_results_)[keep].copy()
        result.insert(0, "model", name)
        candidates.append(result)
        for fold, (train, valid) in enumerate(cv, start=1):
            model = make_model(name, spec, settings[name]).fit(X.iloc[train], y.iloc[train])
            pred = model.predict_proba(X.iloc[valid])[:, 1]
            truth = y.iloc[valid]
            assert np.isclose(average_precision_score(truth, pred),
                              result.loc[search.best_index_, f"split{fold-1}_test_score"])
            oof.append(pd.DataFrame({"session_id": truth.index, "cv_fold": fold,
                                     "model": name, "revenue": truth.to_numpy(), "probability": pred}))
            if name in {"Lasso", "Screened Ridge"}:
                values = get_coefficients(model)
                available = model.named_steps["prep"].get_feature_names_out()
                selected = values.index[values.abs().ge(EPS)] if name == "Lasso" else values.index
                selections.extend((name, fold, feature, feature in selected) for feature in available)
                retention.append((name, fold, len(available), len(selected)))
        available_count = selected_count = None
        if name != "Baseline":
            values = get_coefficients(fitted[name])
            available_count = len(fitted[name].named_steps["prep"].get_feature_names_out())
            selected_count = int(values.abs().ge(EPS).sum()) if name == "Lasso" else len(values)
            coefficients.extend((name, feature, value) for feature, value in values.items())
        summary.append(dict(model=name, mean_cv_ap=search.best_score_,
                            sd_cv_ap=result.loc[search.best_index_, "std_test_score"],
                            model_C=settings[name].get("model__C"),
                            screen_C=settings[name].get("screen__estimator__C"),
                            full_train_available=available_count, full_train_retained=selected_count,
                            candidates=len(result), search_and_refit_seconds=elapsed))
    winner = max(summary[1:], key=lambda row: row["mean_cv_ap"])["model"]
    pd.DataFrame(summary).to_csv(output / "cv_summary.csv", index=False)
    pd.concat(candidates).to_csv(output / "cv_grid.csv", index=False)
    fold_predictions = pd.concat(oof).sort_values(["model", "session_id"])
    assert fold_predictions.groupby("model")["session_id"].nunique().eq(len(X)).all()
    fold_predictions.to_csv(output / "oof_predictions.csv", index=False)
    fold_selection = pd.DataFrame(selections, columns=["model", "cv_fold", "feature", "selected"])
    frequency = (fold_selection.groupby(["model", "feature"])["selected"]
                 .agg(folds_available="size", folds_selected="sum").reset_index())
    frequency["selection_frequency_when_available"] = frequency.folds_selected / frequency.folds_available
    frequency.to_csv(output / "selection_frequency.csv", index=False)
    fold_selection.to_csv(output / "selection_by_fold.csv", index=False)
    pd.DataFrame(retention, columns=["model", "cv_fold", "available", "retained"]).to_csv(
        output / "retention_by_fold.csv", index=False)
    pd.DataFrame(coefficients, columns=["model", "feature", "coefficient"]).to_csv(
        output / "full_train_coefficients.csv", index=False)
    return settings, winner


def coefficient_path(X, y, spec, settings, output):
    rows = []
    for c in C_GRID:
        model = make_model("Lasso", spec, {"model__C": c}).fit(X, y)
        rows.extend((c, feature, value, abs(value) >= EPS)
                    for feature, value in get_coefficients(model).items())
    path = pd.DataFrame(rows, columns=["C", "feature", "coefficient", "selected"])
    path.to_csv(output / "lasso_path.csv", index=False)
    chosen = settings["Lasso"]["model__C"]
    chart = path.pivot(index="C", columns="feature", values="coefficient")
    counts = path.groupby("C")["selected"].sum()
    assert int(counts.loc[chosen]) == int(pd.read_csv(output / "cv_summary.csv").set_index("model")
                                           .loc["Lasso", "full_train_retained"])
    draw_path(chart, counts, chosen, output / "lasso_path.png")


def draw_path(chart, counts, chosen, out_file):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.edgecolor": "#9A9A9A",
                         "text.color": "#1D1D1D", "axes.labelcolor": "#1D1D1D"})
    fig, (ax, count_ax) = plt.subplots(2, 1, sharex=True, figsize=(7.8, 4.1),
                                      gridspec_kw={"height_ratios": [2.6, 1]})
    focus = {"ExitRates": ("#286677", "Exit rate"), "ProductRelated": ("#B58000", "Product pages"),
             "BounceRates": ("#8F4D36", "Bounce rate")}
    focus = {feature: style for feature, style in focus.items() if feature in chart}
    ax.plot(chart.index, chart.drop(columns=list(focus)), color="#BDC2C4", alpha=0.7, linewidth=0.8)
    for feature, (color, label) in focus.items():
        ax.plot(chart.index, chart[feature], color=color, linewidth=2.0, label=label)
    ax.axhline(0, color="#8E8E8E", linewidth=0.65)
    ax.set_ylabel("Logistic coefficient")
    ax.legend(loc="lower left", ncol=1, frameon=False, fontsize=9, labelspacing=0.3)
    count_ax.plot(counts.index, counts, color="#286677", marker="o", markersize=3)
    count_ax.scatter(chosen, counts.loc[chosen], color="#FFC900", edgecolors="#805F00", zorder=3)
    count_ax.set_ylabel("Retained")
    count_ax.set_xlabel("C  (larger C = weaker penalty)")
    count_ax.set_xscale("log")
    count_ax.set_xticks([.001, .01, .1, 1., 10., 100.], ["0.001", "0.01", "0.1", "1", "10", "100"])
    for panel in (ax, count_ax):
        panel.axvline(chosen, color="#9A7200", linewidth=1.15, linestyle="--", zorder=2)
        panel.grid(axis="y", color="#E6E3DE", linewidth=0.65)
        panel.set_axisbelow(True)
        panel.tick_params(axis="y", length=0)
    fig.tight_layout(pad=0.8, h_pad=0.4)
    fig.savefig(out_file, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    X, y, cv = load_training()
    assert len(X) == 9864 and y.sum() == 1526
    np.testing.assert_array_equal(np.sort(np.concatenate([v for _, v in cv])), np.arange(len(X)))
    locked = {}
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.filterwarnings("error", category=ConvergenceWarning)
        warnings.filterwarnings("ignore", message="Found unknown categories.*", category=UserWarning)
        for spec in EXCLUDE:
            output = args.output / spec
            output.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(prefix=".cv-", dir=Path.cwd()) as temporary:
                settings, winner = fit_models(X, y, cv, spec, output, Memory(temporary, verbose=0))
            coefficient_path(X, y, spec, settings, output)
            locked[spec] = {"highest_mean_cv_ap_logistic_model": winner, "model_params": settings}
            print(spec, winner, flush=True)
    (args.output / "selected_models.json").write_text(json.dumps(locked, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
