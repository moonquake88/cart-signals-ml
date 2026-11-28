"""Reproduce Member A's split, audit, training EDA, figure and brief."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from preprocessing import (CATEGORICAL, COUNTS, DERIVED, DURATIONS, MANIFEST, NUMERIC,
                           ROOT, add_features, build_manifest, load_training, read_manifest,
                           read_source)


OUT = ROOT / "results"
TEAL, BLUE, INK, GRAY, LIGHT = "#007568", "#356AA0", "#152F3C", "#48606A", "#D9E1E2"
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
BANDS = {
    "ProductRelated": ([-np.inf, 5, 15, 35, 75, np.inf], ["0–5", "6–15", "16–35", "36–75", "76+"]),
    "ExitRates": ([-np.inf, .01, .03, .05, .10, np.inf], ["0–1%", ">1–3%", ">3–5%", ">5–10%", ">10%"]),
}


def audit(df):
    missing = df.isna().sum()
    if (len(df), df.shape[1] - 1, int(df.Revenue.sum())) != (12330, 17, 1908):
        raise ValueError("UCI reference totals do not match")
    if missing.sum() or not np.isfinite(df[NUMERIC]).all().all():
        raise ValueError("Unexpected missing or non-finite values")
    if (df[NUMERIC] < 0).any().any() or (df[["BounceRates", "ExitRates", "SpecialDay"]] > 1).any().any():
        raise ValueError("Unexpected numeric value outside its domain")
    if df[COUNTS].mod(1).ne(0).any().any():
        raise ValueError("Fractional page counts")
    rows = []
    for col in df:
        role = "target" if col == "Revenue" else ("categorical" if col in CATEGORICAL else "numeric")
        rows.append((col, role, missing[col], col != "Revenue" and col != "PageValues"))
    pd.DataFrame(rows, columns=["source_field", "role", "missing", "in_primary_model"]).to_csv(
        OUT / "source_audit.csv", index=False)


def describe_training(X, y):
    train = add_features(X).assign(Revenue=y)
    numeric = []
    for group, part in [("all", train), ("no_purchase", train[y.eq(0)]), ("purchase", train[y.eq(1)])]:
        stats = part[NUMERIC + DERIVED].describe(percentiles=[.25, .5, .75, .99]).T
        stats["group"] = group
        numeric.append(stats.rename_axis("feature").reset_index())
    pd.concat(numeric).to_csv(OUT / "numeric_train.csv", index=False)
    cats = []
    for col in CATEGORICAL:
        tab = train.groupby(col)["Revenue"].agg(sessions="size", purchases="sum").reset_index()
        if col == "Month":
            tab = tab.sort_values(col, key=lambda s: s.map(MONTHS.index))
        tab = tab.rename(columns={col: "level"}).assign(feature=col)
        tab["share_of_training"] = tab.sessions / len(train)
        tab["rare_under_1pct"] = tab.share_of_training.lt(.01)
        tab["purchase_rate"] = tab.purchases / tab.sessions
        cats.append(tab)
    cats = pd.concat(cats, ignore_index=True)
    cats.to_csv(OUT / "categories_train.csv", index=False)
    bands = []
    for col, (edges, labels) in BANDS.items():
        cut = pd.cut(train[col], bins=edges, labels=labels, right=True)
        tab = train.groupby(cut, observed=False)["Revenue"].agg(sessions="size", purchases="sum")
        tab["purchase_rate"] = tab.purchases / tab.sessions
        bands.append(tab.rename_axis("band").reset_index().assign(feature=col))
    bands = pd.concat(bands, ignore_index=True)
    bands.to_csv(OUT / "chart_data_train.csv", index=False)
    return train, cats, bands


def label(fig, x, y, s, size=11, color=INK, bold=False):
    fig.text(x, y, s, fontsize=size, color=color, weight="bold" if bold else "normal",
             ha="left", va="top", linespacing=1.50)


def rule(fig, x1, x2, y):
    fig.add_artist(Line2D([x1, x2], [y, y], transform=fig.transFigure, color=LIGHT, linewidth=.85))


def plot_bands(fig, bands, baseline, rect):
    left, right, bottom, top = rect
    grid = fig.add_gridspec(1, 2, left=left, right=right, bottom=bottom, top=top, wspace=.32)
    for j, (col, title, color) in enumerate([("ProductRelated", "Product pages viewed", TEAL),
                                             ("ExitRates", "Session exit rate", BLUE)]):
        ax = fig.add_subplot(grid[0, j])
        rows = bands[bands.feature.eq(col)]
        x = np.arange(len(rows))
        ax.bar(x, rows.purchase_rate, width=.64, color=color, zorder=2)
        for pos, val in zip(x, rows.purchase_rate):
            ax.text(pos, val + .008, f"{val:.1%}", ha="center", color=INK, fontsize=9, weight="bold")
        ax.axhline(baseline, color=GRAY, lw=1.0, linestyle=(0, (3, 3)), zorder=3)
        ax.set_xticks(x, rows.band, fontsize=9)
        ax.set(ylim=(0, .335), yticks=[0, .1, .2, .3])
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        ax.tick_params(length=0, labelcolor=GRAY, labelsize=9)
        ax.grid(axis="y", color=LIGHT, lw=.7, zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "left", "right"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(LIGHT)
        ax.set_title(title, loc="left", fontsize=13, color=INK, fontweight="bold", pad=7)


def report(df, train, cats, bands):
    n = len(train)
    buyers = int(train.Revenue.sum())
    base = buyers / n
    by = train.groupby("Revenue").median(numeric_only=True)
    source = "Sakar & Kastro (2018), UCI Machine Learning Repository. doi.org/10.24432/C5F88Q"
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    fig = plt.figure(figsize=(11.2, 5.4), facecolor="white")
    label(fig, .07, .96, "Purchase rate by browsing behavior", 22, bold=True)
    label(fig, .07, .85, f"Training sessions  ·  n = {n:,}  ·  Dashed line = overall purchase rate ({base:.1%})",
          11, GRAY)
    plot_bands(fig, bands, base, (.09, .965, .20, .69))
    label(fig, .07, .085, f"Source: {source}", 8.5, GRAY)
    fig.savefig(OUT / "browsing_and_purchase.png", dpi=200)
    plt.close(fig)

    def page(num):
        fig = plt.figure(figsize=(8.27, 10.8), facecolor="white")
        label(fig, .08, .965, "CART SIGNALS     /     DSC5001", 10, TEAL, True)
        rule(fig, .08, .92, .945)
        rule(fig, .08, .92, .075)
        label(fig, .08, .06, "MEMBER A    /    DATA AUDIT AND EXPLORATION", 8, GRAY)
        label(fig, .86, .06, f"{num} / 2", 8, GRAY)
        return fig

    with PdfPages(OUT / "Member_A_Brief.pdf", metadata={"Title": "Cart Signals | Data audit and training-set exploration"}) as pdf:
        fig = page(1)
        label(fig, .08, .906, "Browsing and purchase", 27, bold=True)
        label(fig, .08, .851, f"Training-set evidence   ·   {n:,} sessions   ·   {buyers:,} purchases ({base:.2%})", 11, GRAY)
        label(fig, .08, .79, "Purchase rate across observed browsing bands", 16, bold=True)
        plot_bands(fig, bands, base, (.115, .915, .505, .69))
        label(fig, .08, .459, f"Both charts show purchases divided by sessions in each band. The dashed line\n"
              f"marks the training average ({base:.1%}). Each session appears once per panel.", 10, GRAY)
        a = bands[bands.feature.eq("ProductRelated")].iloc[[0, -1]]
        b = bands[bands.feature.eq("ExitRates")].iloc[[0, -1]]
        label(fig, .08, .365, "Product engagement", 14, TEAL, True)
        label(fig, .08, .331, f"At 0–5 product pages, {a.iloc[0].purchases:,} of {a.iloc[0].sessions:,} sessions ended in purchase ({a.iloc[0].purchase_rate:.1%}).\n"
              f"At 76 or more pages, {a.iloc[1].purchases:,} of {a.iloc[1].sessions:,} did ({a.iloc[1].purchase_rate:.1%}). Median product-page counts\n"
              f"were {by.loc[1, 'ProductRelated']:.0f} for purchase sessions and {by.loc[0, 'ProductRelated']:.0f} for other sessions.", 10.5)
        label(fig, .08, .226, "Exit behavior", 14, BLUE, True)
        label(fig, .08, .191, f"Purchase rates ranged from {b.iloc[0].purchase_rate:.1%} at exit rates up to 1% to {b.iloc[1].purchase_rate:.1%} above 10%.\n"
              f"The highest exit-rate band contained {b.iloc[1].purchases:,} purchases in {b.iloc[1].sessions:,} sessions. These are\n"
              "unadjusted associations from completed sessions at one retailer.", 10.5)
        pdf.savefig(fig)
        plt.close(fig)

        fig = page(2)
        label(fig, .08, .907, "Data checks and model inputs", 24, bold=True)
        label(fig, .08, .85, "Source and split", 14, TEAL, True)
        label(fig, .08, .815, f"The UCI file contains {len(df):,} sessions, 17 predictors and {df.Revenue.sum():,} purchases. All fields\n"
              f"are complete. The file contains {df.duplicated().sum()} repeated rows beyond the first occurrence.\n"
              "We retained them because UCI describes the sessions as belonging to distinct users.\n"
              f"Stratification on Revenue (seed 5001) assigned {n:,} sessions to training and\n"
              f"{len(df)-n:,} to holdout. The manifest also fixes five stratified folds within training.", 10.4)
        label(fig, .08, .652, "Training findings that affect preprocessing", 14, TEAL, True)
        product = train.ProductRelated_Duration
        other = int(train.VisitorType.eq("Other").sum())
        label(fig, .08, .614, f"•  Product-page duration is right-skewed. Its median is {product.median():,.1f}, its 99th percentile\n"
              f"   is {product.quantile(.99):,.1f}, and its maximum is {product.max():,.1f} in the recorded time units.\n"
              "   We retained the upper tail and report medians for group comparisons.\n"
              f"•  The Other visitor category appears {other} times ({other/n:.2%}). Across seven categorical\n"
              f"   fields, {int(cats.rare_under_1pct.sum())} levels each cover under 1% of training sessions. All levels are retained.\n"
              f"•  {int(train.TotalPages.eq(0).sum())} training sessions have zero total pages. Their time per page is set to zero.", 10.2)
        label(fig, .08, .422, "Shared preprocessing", 14, TEAL, True)
        label(fig, .08, .385, "Total pages sums administrative, informational and product page counts. Time per\n"
              "page divides their combined durations by total pages. The primary model excludes\n"
              "PageValues because its construction uses transaction value. The pipeline supports\n"
              "a second specification including it and a third excluding all three analytics metrics.\n"
              "Each fold learns category levels and logistic scaling from its own fit rows. Forest\n"
              "inputs use the same categorical encoding and keep numeric values on their raw scale.", 10.2)
        label(fig, .08, .191, "Handoff", 13, TEAL, True)
        label(fig, .08, .158, "Use the saved row IDs and folds for every model. Total pages equals the sum of its\n"
              "three source counts, so their unpenalized coefficients are not uniquely identifiable.", 10)
        label(fig, .08, .098, source, 8, GRAY)
        pdf.savefig(fig)
        plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    df = read_source()
    audit(df)
    manifest = build_manifest(df)
    if MANIFEST.exists():
        pd.testing.assert_frame_equal(read_manifest(df), manifest, check_dtype=False)
    else:
        manifest.to_csv(MANIFEST)
    X, y, _ = load_training()
    train, cats, bands = describe_training(X, y)
    report(df, train, cats, bands)
    print(f"Validated {len(df):,} source sessions. Wrote EDA for {len(train):,} training sessions to {OUT}.")


if __name__ == "__main__":
    main()
