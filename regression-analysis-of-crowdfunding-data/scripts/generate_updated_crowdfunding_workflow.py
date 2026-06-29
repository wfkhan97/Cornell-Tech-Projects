#!/usr/bin/env python3
"""Generate and optionally run the updated crowdfunding notebook workflow.

The generated notebook is intentionally self-contained. It uses pandas/numpy
only, so it can run in the bundled workspace runtime without statsmodels,
sklearn, scipy, matplotlib, or nbformat.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = ROOT / "crowdfunding_updated_selection_workflow.ipynb"


def md(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": text.strip("\n").splitlines(keepends=True),
    }


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.strip("\n").splitlines(keepends=True),
    }


CELLS = [
    md(
        """
# Updated Crowdfunding Linear Regression Workflow

This notebook rebuilds the model-selection workflow around the columns that are actually present in the updated training CSV. The final model remains an Excel-compatible linear regression: every selected term is either already in the file or can be constructed with standard Excel formulas before using Excel's Regression tool.

The workflow intentionally separates three ideas:

1. Inspect and classify the real columns, including prebuilt transformations, dummies, and interactions.
2. Use class-style forward selection and backward elimination with adjusted R-squared as the stepwise criterion.
3. Pick the final model using validation and internal-holdout prediction metrics, with a bias toward smaller models when gains are tiny.
"""
    ),
    code(
        """
from pathlib import Path
from datetime import datetime
import json
import math
import os
import random
import warnings

import numpy as np
import pandas as pd

try:
    from IPython.display import HTML, display
except Exception:
    HTML = lambda x: x
    display = print

pd.set_option("display.max_columns", 120)
pd.set_option("display.width", 160)
warnings.filterwarnings("ignore", category=RuntimeWarning)
"""
    ),
    md(
        """
## Configuration

Each execution creates a fresh random internal holdout of 100 to 250 rows. The selected model is then refit on the full training data for final coefficients and Excel-style output.
"""
    ),
    code(
        """
ROOT = Path.cwd()
TRAIN_FILE = ROOT / "CrowdfundingTrain.csv"
TEST_FILE = ROOT / "CrowdfundingTest.csv"
OUTPUT_DIR = ROOT / "model_runs" / "updated_selection_workflow"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "CampaignPerformance"
ID_COLS = ["No."]
EXCLUDED_FROM_MODEL = set(ID_COLS + [TARGET, "AmountRaised"])
MAX_TERMS = 16
VALIDATION_FRACTION = 0.20
SMALL_R2_TIE = 0.002
RUN_TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")

rng = np.random.default_rng()
holdout_size = int(rng.integers(100, 251))

print(f"Run timestamp: {RUN_TIMESTAMP}")
print(f"Internal holdout size: {holdout_size}")
print(f"Output folder: {OUTPUT_DIR}")
"""
    ),
    md(
        """
## Load Data And Inspect Real Columns

The updated training file already includes several engineered predictors. The test file is rawer, so later cells reconstruct the same Excel-compatible columns where they are missing.
"""
    ),
    code(
        """
train_raw = pd.read_csv(TRAIN_FILE)
test_raw = pd.read_csv(TEST_FILE)

print("Training shape:", train_raw.shape)
print("Test shape:", test_raw.shape)

column_overview = pd.DataFrame({
    "column": train_raw.columns,
    "dtype": [str(train_raw[c].dtype) for c in train_raw.columns],
    "missing": [int(train_raw[c].isna().sum()) for c in train_raw.columns],
    "unique": [int(train_raw[c].nunique(dropna=False)) for c in train_raw.columns],
})
display(column_overview)

print("Columns present in train but missing from test:")
display(pd.DataFrame({"train_only_column": sorted(set(train_raw.columns) - set(test_raw.columns))}))
"""
    ),
    md(
        """
## Excel-Compatible Feature Construction

This function does not overwrite engineered training columns that already exist. It only fills missing engineered columns, which is mainly needed for the test set.

Excel equivalents:

- `Ln_AdSpend`: `=ROUND(LN(AdSpend+1),2)` to match the rounded training column.
- `Ln_CampaignGoal`: `=LN(CampaignGoal)`.
- Category and emotion dummies: `=--(Category=\"Politics\")`, etc.
- Story-emotion interactions: `=Story*Emotion_Anger`, etc.
"""
    ),
    code(
        """
def prepare_excel_compatible_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    if "AdSpend" in out.columns and "Ln_AdSpend" not in out.columns:
        out["Ln_AdSpend"] = np.round(np.log1p(pd.to_numeric(out["AdSpend"], errors="coerce")), 2)

    if "CampaignGoal" in out.columns and "Ln_CampaignGoal" not in out.columns:
        out["Ln_CampaignGoal"] = np.log(pd.to_numeric(out["CampaignGoal"], errors="coerce"))

    if "Category" in out.columns:
        for value in ["Politics", "Education", "Health"]:
            col = f"Category_{value}"
            if col not in out.columns:
                out[col] = (out["Category"].astype(str) == value).astype(int)

    if "Emotion" in out.columns:
        for value in ["Sadness", "Anger", "Happiness", "Hope"]:
            col = f"Emotion_{value}"
            if col not in out.columns:
                out[col] = (out["Emotion"].astype(str) == value).astype(int)

    if "Story" in out.columns:
        for value in ["Sadness", "Anger", "Happiness", "Hope"]:
            emotion_col = f"Emotion_{value}"
            interaction_col = f"Story_{value}"
            if emotion_col in out.columns and interaction_col not in out.columns:
                out[interaction_col] = pd.to_numeric(out["Story"], errors="coerce").fillna(0).astype(int) * out[emotion_col].astype(int)

    return out


train = prepare_excel_compatible_features(train_raw)
test = prepare_excel_compatible_features(test_raw)

print("Prepared training shape:", train.shape)
print("Prepared test shape:", test.shape)
"""
    ),
    md(
        """
## Column Classification

The classification below is diagnostic. The actual model candidate pool is built after this step with dummy-trap safeguards.
"""
    ),
    code(
        """
def is_binary_series(s: pd.Series) -> bool:
    vals = set(pd.Series(s.dropna().unique()).tolist())
    return len(vals) <= 2 and vals.issubset({0, 1, 0.0, 1.0})


def classify_columns(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in df.columns:
        dtype = str(df[col].dtype)
        if col == TARGET:
            kind = "target"
        elif col in ID_COLS:
            kind = "identifier"
        elif col == "AmountRaised":
            kind = "leakage_or_unavailable_in_test"
        elif df[col].dtype == "object":
            kind = "raw categorical"
        elif col.startswith("Ln_"):
            kind = "transformed"
        elif col.startswith("Category_") or col.startswith("Emotion_"):
            kind = "categorical dummy"
        elif "_" in col and is_binary_series(df[col]):
            kind = "interaction-style predictor"
        elif is_binary_series(df[col]):
            kind = "raw binary"
        elif np.issubdtype(df[col].dtype, np.number):
            kind = "raw numeric"
        else:
            kind = "other"
        rows.append({
            "column": col,
            "classification": kind,
            "dtype": dtype,
            "unique": int(df[col].nunique(dropna=False)),
            "missing": int(df[col].isna().sum()),
        })
    return pd.DataFrame(rows)


classification = classify_columns(train)
display(classification)
"""
    ),
    md(
        """
## Exploratory Analysis

These summaries are intentionally raw-data first: distributions, categorical averages, and simple target correlations. They help inform whether the automated model choices make substantive sense.
"""
    ),
    code(
        """
numeric_cols = [
    c for c in train.select_dtypes(include=[np.number]).columns
    if c not in ID_COLS and c != TARGET
]

summary = train[numeric_cols + [TARGET]].describe().T
summary["missing"] = train[numeric_cols + [TARGET]].isna().sum()
display(summary)

raw_categorical = [c for c in ["Category", "Emotion"] if c in train.columns]
for col in raw_categorical:
    print(f"\\n{col} counts and target average")
    display(
        train.groupby(col, dropna=False)
        .agg(rows=(TARGET, "size"), target_mean=(TARGET, "mean"), target_std=(TARGET, "std"))
        .sort_values("rows", ascending=False)
    )

corr_rows = []
for c in numeric_cols:
    if train[c].nunique(dropna=True) > 1:
        corr_rows.append({"column": c, "corr_with_target": train[[c, TARGET]].corr().iloc[0, 1]})
corr_table = pd.DataFrame(corr_rows).assign(abs_corr=lambda d: d["corr_with_target"].abs()).sort_values("abs_corr", ascending=False)
display(corr_table.head(25))
"""
    ),
    code(
        """
def _bar_svg(values, labels, title, width=620, height=220):
    values = np.asarray(values, dtype=float)
    labels = [str(x) for x in labels]
    if len(values) == 0:
        return "<p>No values to plot.</p>"
    pad_l, pad_b, pad_t, pad_r = 54, 52, 32, 18
    plot_w, plot_h = width - pad_l - pad_r, height - pad_t - pad_b
    vmin = min(0, float(np.nanmin(values)))
    vmax = float(np.nanmax(values))
    span = vmax - vmin if vmax != vmin else 1.0
    bar_w = plot_w / len(values) * 0.72
    pieces = [
        f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg">',
        f'<text x="{width/2}" y="20" text-anchor="middle" font-size="14" font-family="Arial">{title}</text>',
        f'<line x1="{pad_l}" y1="{height-pad_b}" x2="{width-pad_r}" y2="{height-pad_b}" stroke="#555"/>',
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{height-pad_b}" stroke="#555"/>',
    ]
    zero_y = pad_t + plot_h * (1 - (0 - vmin) / span)
    pieces.append(f'<line x1="{pad_l}" y1="{zero_y:.1f}" x2="{width-pad_r}" y2="{zero_y:.1f}" stroke="#999" stroke-dasharray="3,3"/>')
    for i, (v, lab) in enumerate(zip(values, labels)):
        x = pad_l + (i + 0.14) * plot_w / len(values)
        y = pad_t + plot_h * (1 - (v - vmin) / span)
        h = abs(zero_y - y)
        top = min(y, zero_y)
        color = "#4472C4" if v >= 0 else "#C55A11"
        pieces.append(f'<rect x="{x:.1f}" y="{top:.1f}" width="{bar_w:.1f}" height="{max(h,1):.1f}" fill="{color}" opacity="0.82"/>')
        pieces.append(f'<text x="{x+bar_w/2:.1f}" y="{height-28}" text-anchor="middle" font-size="10" font-family="Arial" transform="rotate(-25 {x+bar_w/2:.1f},{height-28})">{lab[:18]}</text>')
    pieces.append("</svg>")
    return "".join(pieces)


def _hist_svg(series, title, bins=24, width=620, height=220):
    x = pd.to_numeric(series, errors="coerce").dropna().to_numpy()
    counts, edges = np.histogram(x, bins=bins)
    labels = [f"{edges[i]:.2g}" for i in range(len(counts))]
    return _bar_svg(counts, labels, title, width=width, height=height)


display(HTML(_hist_svg(train[TARGET], "CampaignPerformance distribution")))
display(HTML(_hist_svg(train["CampaignGoal"], "CampaignGoal distribution")))
display(HTML(_hist_svg(train["AdSpend"], "AdSpend distribution")))
display(HTML(_bar_svg(corr_table.head(12)["corr_with_target"], corr_table.head(12)["column"], "Top simple correlations with target")))
"""
    ),
    md(
        """
## Candidate Pool With Dummy-Trap Safeguards

The pool uses real columns from the prepared data, but avoids perfect collinearity:

- Category baseline: `Health`, so the model may use `Category_Education` and `Category_Politics`.
- Emotion baseline: `Hope`, so the model may use `Emotion_Anger`, `Emotion_Happiness`, and `Emotion_Sadness`.
- Story-emotion interaction baseline: `Story_Hope`, so the model may use the other Story x Emotion terms alongside `Story`.

`AmountRaised` is excluded because it is not available in the test data.
"""
    ),
    code(
        """
preferred_candidate_order = [
    "Duration", "PriorCampaigns", "PictureCount", "WordCount",
    "AdSpend", "Ln_AdSpend", "Featured", "Story",
    "CampaignGoal", "Ln_CampaignGoal",
    "Category_Education", "Category_Politics",
    "Emotion_Anger", "Emotion_Happiness", "Emotion_Sadness",
    "Story_Anger", "Story_Happiness", "Story_Sadness",
]

candidate_pool = [
    c for c in preferred_candidate_order
    if c in train.columns and c in test.columns and c not in EXCLUDED_FROM_MODEL
]

candidate_notes = []
for c in candidate_pool:
    cls = classification.loc[classification["column"].eq(c), "classification"].iloc[0]
    candidate_notes.append({
        "candidate": c,
        "classification": cls,
        "train_unique": int(train[c].nunique(dropna=False)),
        "test_available_after_preparation": c in test.columns,
    })

candidate_table = pd.DataFrame(candidate_notes)
display(candidate_table)
print(f"Candidate count: {len(candidate_pool)}")
"""
    ),
    md(
        """
## Excel-Style Regression Functions

These helpers reproduce the regression statistics, ANOVA, coefficients, standard errors, t statistics, p-values, and 95% intervals expected from Excel's Regression output.
"""
    ),
    code(
        """
def _betacf(a, b, x):
    max_iter = 200
    eps = 3e-14
    fpmin = 1e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def regularized_betainc(a, b, x):
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def t_cdf(t_value, df):
    if df <= 0 or not np.isfinite(t_value):
        return np.nan
    x = df / (df + t_value * t_value)
    ib = regularized_betainc(df / 2.0, 0.5, x)
    return 1.0 - 0.5 * ib if t_value >= 0 else 0.5 * ib


def t_p_value_two_sided(t_value, df):
    cdf = t_cdf(abs(float(t_value)), df)
    if np.isnan(cdf):
        return np.nan
    return max(0.0, min(1.0, 2.0 * (1.0 - cdf)))


def f_survival(f_value, df_num, df_den):
    if f_value < 0 or df_num <= 0 or df_den <= 0 or not np.isfinite(f_value):
        return np.nan
    x = (df_num * f_value) / (df_num * f_value + df_den)
    return max(0.0, min(1.0, 1.0 - regularized_betainc(df_num / 2.0, df_den / 2.0, x)))


def t_critical_975(df):
    if df <= 0:
        return np.nan
    lo, hi = 0.0, 50.0
    for _ in range(100):
        mid = (lo + hi) / 2.0
        if t_cdf(mid, df) < 0.975:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def design_matrix(df, features):
    clean = df[[TARGET] + list(features)].apply(pd.to_numeric, errors="coerce").dropna()
    y = clean[TARGET].to_numpy(dtype=float)
    if features:
        x_body = clean[list(features)].to_numpy(dtype=float)
        X = np.column_stack([np.ones(len(clean)), x_body])
    else:
        X = np.ones((len(clean), 1))
    return X, y, clean


def fit_ols_excel(df, features, target=TARGET, label=None):
    features = list(features)
    X, y, clean = design_matrix(df.rename(columns={target: TARGET}), features)
    n = len(y)
    p = len(features)
    if n <= p + 1:
        raise ValueError(f"Not enough rows ({n}) for {p} predictors.")

    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    yhat = X @ coef
    resid = y - yhat
    ybar = y.mean()
    sse = float(np.sum(resid ** 2))
    sst = float(np.sum((y - ybar) ** 2))
    ssr = float(sst - sse)
    df_reg = p
    df_resid = n - p - 1
    df_total = n - 1
    mse = sse / df_resid if df_resid > 0 else np.nan
    msr = ssr / df_reg if df_reg > 0 else np.nan
    f_stat = msr / mse if df_reg > 0 and mse > 0 else np.nan
    r2 = 1.0 - sse / sst if sst > 0 else np.nan
    adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / df_resid if df_resid > 0 and np.isfinite(r2) else np.nan
    standard_error = math.sqrt(mse) if mse >= 0 else np.nan
    multiple_r = math.sqrt(max(0.0, r2)) if np.isfinite(r2) else np.nan
    sig_f = f_survival(f_stat, df_reg, df_resid) if df_reg > 0 else np.nan

    xtx = X.T @ X
    rank = int(np.linalg.matrix_rank(X))
    rank_deficient = rank < X.shape[1]
    try:
        xtx_inv = np.linalg.inv(xtx)
    except np.linalg.LinAlgError:
        xtx_inv = np.linalg.pinv(xtx)

    cov = mse * xtx_inv
    se = np.sqrt(np.maximum(np.diag(cov), 0))
    t_stats = coef / se
    p_vals = [t_p_value_two_sided(v, df_resid) for v in t_stats]
    tcrit = t_critical_975(df_resid)
    lower = coef - tcrit * se
    upper = coef + tcrit * se

    coef_table = pd.DataFrame({
        "Term": ["Intercept"] + features,
        "Coefficients": coef,
        "Standard Error": se,
        "t Stat": t_stats,
        "P-value": p_vals,
        "Lower 95%": lower,
        "Upper 95%": upper,
        "Lower 95.0%": lower,
        "Upper 95.0%": upper,
    })

    reg_stats = pd.DataFrame({
        "Metric": ["Multiple R", "R Square", "Adjusted R Square", "Standard Error", "Observations"],
        "Value": [multiple_r, r2, adj_r2, standard_error, n],
    })

    anova = pd.DataFrame({
        "Source": ["Regression", "Residual", "Total"],
        "df": [df_reg, df_resid, df_total],
        "SS": [ssr, sse, sst],
        "MS": [msr, mse, np.nan],
        "F": [f_stat, np.nan, np.nan],
        "Significance F": [sig_f, np.nan, np.nan],
    })

    return {
        "label": label or "model",
        "features": features,
        "coefficients": dict(zip(["Intercept"] + features, coef)),
        "regression_statistics": reg_stats,
        "anova": anova,
        "coefficients_table": coef_table,
        "r2": r2,
        "adjusted_r2": adj_r2,
        "rmse_in_sample": standard_error,
        "rank_deficient": rank_deficient,
        "rank": rank,
        "n": n,
    }


def predict_from_fit(fit, df):
    features = fit["features"]
    X = np.column_stack([np.ones(len(df)), df[features].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)]) if features else np.ones((len(df), 1))
    coefs = np.array([fit["coefficients"]["Intercept"]] + [fit["coefficients"][f] for f in features], dtype=float)
    return X @ coefs


def prediction_metrics(fit, df, label):
    y = pd.to_numeric(df[TARGET], errors="coerce").to_numpy(dtype=float)
    yhat = predict_from_fit(fit, df)
    resid = y - yhat
    sse = float(np.sum(resid ** 2))
    sst = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - sse / sst if sst > 0 else np.nan
    rmse = math.sqrt(float(np.mean(resid ** 2)))
    return {f"{label}_R_squared": r2, f"{label}_RMSE": rmse}
"""
    ),
    md(
        """
## Stability Checks

The final model is still ordinary least squares, but these checks flag multicollinearity and unstable designs before we trust the output.
"""
    ),
    code(
        """
def feature_set_is_valid(df, features):
    features = list(features)
    if len(features) > MAX_TERMS:
        return False
    X, y, clean = design_matrix(df, features)
    if len(clean) <= len(features) + 1:
        return False
    if any(clean[f].nunique(dropna=True) <= 1 for f in features):
        return False
    return int(np.linalg.matrix_rank(X)) == X.shape[1]


def vif_table(df, features):
    rows = []
    if len(features) <= 1:
        return pd.DataFrame(columns=["Term", "VIF"])
    clean = df[features].apply(pd.to_numeric, errors="coerce").dropna()
    for term in features:
        y = clean[term].to_numpy(dtype=float)
        others = [f for f in features if f != term]
        X = np.column_stack([np.ones(len(clean)), clean[others].to_numpy(dtype=float)])
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        yhat = X @ coef
        sse = float(np.sum((y - yhat) ** 2))
        sst = float(np.sum((y - y.mean()) ** 2))
        r2 = 1 - sse / sst if sst > 0 else np.nan
        vif = np.inf if r2 >= 0.999999 else 1 / (1 - r2) if np.isfinite(r2) else np.nan
        rows.append({"Term": term, "VIF": vif})
    return pd.DataFrame(rows).sort_values("VIF", ascending=False)


def stability_warnings(df, features):
    warnings_out = []
    X, y, clean = design_matrix(df, features)
    if np.linalg.matrix_rank(X) < X.shape[1]:
        warnings_out.append("Rank-deficient design matrix; remove collinear terms.")
    if len(features) > 0:
        x_body = clean[features].to_numpy(dtype=float)
        scales = x_body.std(axis=0)
        keep = scales > 0
        if keep.any():
            z = (x_body[:, keep] - x_body[:, keep].mean(axis=0)) / scales[keep]
            design = np.column_stack([np.ones(len(z)), z])
            condition_number = float(np.linalg.cond(design))
            if condition_number > 30:
                warnings_out.append(f"High condition number after standardization: {condition_number:.1f}.")
        vt = vif_table(clean, features)
        if not vt.empty and np.isfinite(vt["VIF"]).any():
            max_vif = float(vt["VIF"].replace(np.inf, np.nan).max())
            if max_vif > 10:
                warnings_out.append(f"High VIF detected: max finite VIF {max_vif:.1f}.")
        if np.isinf(vt["VIF"]).any():
            warnings_out.append("Infinite VIF detected; terms are nearly perfectly collinear.")
    return warnings_out


def max_finite_vif(df, features):
    vt = vif_table(df, features)
    if vt.empty:
        return 0.0
    vals = vt["VIF"].replace(np.inf, np.nan).dropna()
    return float(vals.max()) if len(vals) else np.inf


def refine_for_stability(df, features, max_allowed_vif=10.0, max_adj_r2_loss=0.0015):
    refined = list(features)
    if len(refined) <= 1:
        return refined

    current_fit = fit_ols_excel(df, refined, label="stability_refinement_start")
    current_adj = current_fit["adjusted_r2"]

    while len(refined) > 1 and max_finite_vif(df, refined) > max_allowed_vif:
        trials = []
        for candidate in refined:
            trial = [f for f in refined if f != candidate]
            if not feature_set_is_valid(df, trial):
                continue
            fit = fit_ols_excel(df, trial, label=f"drop_{candidate}_for_stability")
            adj_loss = current_adj - fit["adjusted_r2"]
            trials.append({
                "drop": candidate,
                "features": trial,
                "adjusted_r2": fit["adjusted_r2"],
                "adj_loss": adj_loss,
                "max_vif": max_finite_vif(df, trial),
            })
        acceptable = [t for t in trials if t["adj_loss"] <= max_adj_r2_loss]
        if not acceptable:
            break
        best = sorted(acceptable, key=lambda t: (t["max_vif"], t["adj_loss"], len(t["features"])))[0]
        refined = best["features"]
        current_adj = best["adjusted_r2"]

    return refined
"""
    ),
    md(
        """
## Random Internal Holdout And Validation Split

The internal holdout is never used by the stepwise algorithms. A validation subset from the remaining data is used to compare candidate specifications before the model is refit on all training rows.
"""
    ),
    code(
        """
all_indices = np.arange(len(train))
holdout_indices = rng.choice(all_indices, size=holdout_size, replace=False)
holdout_mask = np.zeros(len(train), dtype=bool)
holdout_mask[holdout_indices] = True

internal_holdout = train.loc[holdout_mask].reset_index(drop=True)
search_data = train.loc[~holdout_mask].reset_index(drop=True)

validation_size = max(1, int(round(len(search_data) * VALIDATION_FRACTION)))
validation_indices = rng.choice(np.arange(len(search_data)), size=validation_size, replace=False)
validation_mask = np.zeros(len(search_data), dtype=bool)
validation_mask[validation_indices] = True

validation_data = search_data.loc[validation_mask].reset_index(drop=True)
selection_data = search_data.loc[~validation_mask].reset_index(drop=True)

print("Selection rows:", len(selection_data))
print("Validation rows:", len(validation_data))
print("Internal holdout rows:", len(internal_holdout))
"""
    ),
    md(
        """
## Forward Selection

Class logic used here: start from the null model, add one variable at a time, track adjusted R-squared, keep the addition only if adjusted R-squared improves, and stop when there is no improving addition or the 16-term limit is reached.
"""
    ),
    code(
        """
def forward_selection(df, candidates, max_terms=MAX_TERMS):
    selected = []
    remaining = list(candidates)
    log_rows = []
    current_fit = fit_ols_excel(df, selected, label="forward_null")
    current_adj = current_fit["adjusted_r2"]
    step = 0

    while remaining and len(selected) < max_terms:
        step += 1
        evaluated = []
        for candidate in remaining:
            trial_features = selected + [candidate]
            if not feature_set_is_valid(df, trial_features):
                log_rows.append({
                    "step": step, "candidate": candidate, "trial_terms": len(trial_features),
                    "adjusted_r2": np.nan, "delta_adjusted_r2": np.nan, "action": "skipped_collinear_or_invalid"
                })
                continue
            fit = fit_ols_excel(df, trial_features, label=f"forward_step_{step}_{candidate}")
            evaluated.append((candidate, fit["adjusted_r2"], fit))
            log_rows.append({
                "step": step, "candidate": candidate, "trial_terms": len(trial_features),
                "adjusted_r2": fit["adjusted_r2"],
                "delta_adjusted_r2": fit["adjusted_r2"] - current_adj,
                "action": "evaluated"
            })

        if not evaluated:
            break

        candidate, best_adj, best_fit = max(evaluated, key=lambda x: x[1])
        if best_adj > current_adj:
            selected.append(candidate)
            remaining.remove(candidate)
            current_adj = best_adj
            log_rows.append({
                "step": step, "candidate": candidate, "trial_terms": len(selected),
                "adjusted_r2": best_adj,
                "delta_adjusted_r2": best_adj - current_fit["adjusted_r2"],
                "action": "selected"
            })
            current_fit = best_fit
        else:
            log_rows.append({
                "step": step, "candidate": None, "trial_terms": len(selected),
                "adjusted_r2": current_adj,
                "delta_adjusted_r2": 0.0,
                "action": "stopped_no_adjusted_r2_improvement"
            })
            break

    return selected, pd.DataFrame(log_rows), current_fit


forward_features, forward_log, forward_fit = forward_selection(selection_data, candidate_pool)
print("Forward-selected terms:", forward_features)
print("Forward adjusted R-squared on selection rows:", round(forward_fit["adjusted_r2"], 6))
display(forward_log.tail(20))
"""
    ),
    md(
        """
## Backward Elimination

Class logic used here: start from a sensible full model, drop one variable at a time, track adjusted R-squared, keep the drop only if adjusted R-squared does not decrease, and stop when every remaining drop would make adjusted R-squared worse.
"""
    ),
    code(
        """
def initial_backward_model(df, candidates, max_terms=MAX_TERMS):
    scored = []
    for c in candidates:
        if df[c].nunique(dropna=True) > 1:
            corr = df[[c, TARGET]].corr().iloc[0, 1]
            scored.append((c, abs(corr) if np.isfinite(corr) else 0.0))
    ordered = [c for c, _ in sorted(scored, key=lambda x: x[1], reverse=True)]
    selected = []
    for c in ordered:
        trial = selected + [c]
        if len(trial) <= max_terms and feature_set_is_valid(df, trial):
            selected.append(c)
    return selected[:max_terms]


def backward_elimination(df, candidates, max_terms=MAX_TERMS):
    selected = initial_backward_model(df, candidates, max_terms=max_terms)
    current_fit = fit_ols_excel(df, selected, label="backward_initial")
    current_adj = current_fit["adjusted_r2"]
    log_rows = [{
        "step": 0, "candidate_removed": None, "terms_after_drop": len(selected),
        "adjusted_r2": current_adj, "delta_adjusted_r2": 0.0, "action": "initial_model",
        "active_terms": ", ".join(selected)
    }]
    step = 0

    while len(selected) > 1:
        step += 1
        evaluated = []
        for candidate in selected:
            trial_features = [f for f in selected if f != candidate]
            if not feature_set_is_valid(df, trial_features):
                log_rows.append({
                    "step": step, "candidate_removed": candidate, "terms_after_drop": len(trial_features),
                    "adjusted_r2": np.nan, "delta_adjusted_r2": np.nan, "action": "skipped_invalid_drop",
                    "active_terms": ", ".join(trial_features)
                })
                continue
            fit = fit_ols_excel(df, trial_features, label=f"backward_step_{step}_drop_{candidate}")
            evaluated.append((candidate, fit["adjusted_r2"], fit, trial_features))
            log_rows.append({
                "step": step, "candidate_removed": candidate, "terms_after_drop": len(trial_features),
                "adjusted_r2": fit["adjusted_r2"],
                "delta_adjusted_r2": fit["adjusted_r2"] - current_adj,
                "action": "evaluated_drop",
                "active_terms": ", ".join(trial_features)
            })

        if not evaluated:
            break

        candidate, best_adj, best_fit, best_features = max(evaluated, key=lambda x: x[1])
        if best_adj >= current_adj:
            delta_from_previous = best_adj - current_adj
            selected = best_features
            current_adj = best_adj
            current_fit = best_fit
            log_rows.append({
                "step": step, "candidate_removed": candidate, "terms_after_drop": len(selected),
                "adjusted_r2": current_adj, "delta_adjusted_r2": delta_from_previous,
                "action": "dropped_no_adjusted_r2_decrease",
                "active_terms": ", ".join(selected)
            })
        else:
            log_rows.append({
                "step": step, "candidate_removed": None, "terms_after_drop": len(selected),
                "adjusted_r2": current_adj, "delta_adjusted_r2": 0.0,
                "action": "stopped_all_drops_reduce_adjusted_r2",
                "active_terms": ", ".join(selected)
            })
            break

    return selected, pd.DataFrame(log_rows), current_fit


backward_start = initial_backward_model(selection_data, candidate_pool)
print("Initial backward model terms:", backward_start)

backward_features, backward_log, backward_fit = backward_elimination(selection_data, candidate_pool)
print("Backward-selected terms:", backward_features)
print("Backward adjusted R-squared on selection rows:", round(backward_fit["adjusted_r2"], 6))
display(backward_log.tail(20))
"""
    ),
    md(
        """
## Candidate Model Comparison

Forward selection and backward elimination form serious candidate hypotheses. The final choice is prediction-focused: validation and internal-holdout metrics matter most, and ties within a small R-squared band go to the smaller model.
"""
    ),
    code(
        """
def ordered_unique(seq):
    out = []
    for x in seq:
        if x not in out:
            out.append(x)
    return out


def top_by_forward_order(features, limit=MAX_TERMS):
    return [f for f in features if f in candidate_pool][:limit]


candidate_models = {
    "forward_selection": forward_features,
    "backward_elimination": backward_features,
}

stable_forward_features = refine_for_stability(selection_data, forward_features)
if stable_forward_features != forward_features and feature_set_is_valid(selection_data, stable_forward_features):
    candidate_models["stability_refined_forward"] = stable_forward_features

stable_backward_features = refine_for_stability(selection_data, backward_features)
if stable_backward_features != backward_features and feature_set_is_valid(selection_data, stable_backward_features):
    candidate_models["stability_refined_backward"] = stable_backward_features

union_features = ordered_unique(forward_features + backward_features)
if len(union_features) <= MAX_TERMS and feature_set_is_valid(selection_data, union_features):
    candidate_models["forward_backward_union"] = union_features

intersection_features = [f for f in forward_features if f in backward_features]
if intersection_features and feature_set_is_valid(selection_data, intersection_features):
    candidate_models["forward_backward_intersection"] = intersection_features

compact_features = ordered_unique([f for f in forward_features if f in backward_features] + forward_features)[: min(MAX_TERMS, max(1, len(forward_features)))]
if compact_features and feature_set_is_valid(selection_data, compact_features):
    candidate_models["compact_forward_first"] = compact_features

comparison_rows = []
candidate_fits = {}
for label, features in candidate_models.items():
    fit = fit_ols_excel(selection_data, features, label=label)
    candidate_fits[label] = fit
    row = {
        "model": label,
        "term_count": len(features),
        "selection_adjusted_R_squared": fit["adjusted_r2"],
        "selection_R_squared": fit["r2"],
        "terms": ", ".join(features),
    }
    row.update(prediction_metrics(fit, validation_data, "validation"))
    row.update(prediction_metrics(fit, internal_holdout, "internal_holdout"))
    row["warnings"] = " | ".join(stability_warnings(selection_data, features))
    row["has_warnings"] = bool(row["warnings"])
    comparison_rows.append(row)

comparison = pd.DataFrame(comparison_rows)
comparison = comparison.sort_values(
    ["internal_holdout_R_squared", "validation_R_squared", "term_count"],
    ascending=[False, False, True],
).reset_index(drop=True)
display(comparison)

best_holdout = comparison["internal_holdout_R_squared"].max()
eligible = comparison[comparison["internal_holdout_R_squared"] >= best_holdout - SMALL_R2_TIE].copy()
eligible = eligible.sort_values(["has_warnings", "term_count", "validation_R_squared", "internal_holdout_R_squared"], ascending=[True, True, False, False])
winning_label = eligible.iloc[0]["model"]
winning_features = candidate_models[winning_label]

print("Winning candidate:", winning_label)
print("Winning terms:", winning_features)
"""
    ),
    md(
        """
## Refit Winning Specification On Full Training Data

This is the model to reproduce in Excel's Regression tool after constructing the same columns.
"""
    ),
    code(
        """
final_fit = fit_ols_excel(train, winning_features, label="final_full_train")
final_warnings = stability_warnings(train, winning_features)
final_vif = vif_table(train, winning_features)

print("Final terms:", winning_features)
print("Warnings:", final_warnings if final_warnings else "None")
display(final_fit["regression_statistics"])
display(final_fit["anova"])
display(final_fit["coefficients_table"])
display(final_vif)
"""
    ),
    md(
        """
## Equation And Test Predictions

The equation is saved as plain text and JSON. The test export replaces the question marks in `CampaignPerformance` with predictions.
"""
    ),
    code(
        """
def format_equation(fit, digits=8):
    coefs = fit["coefficients"]
    pieces = [f"{coefs['Intercept']:.{digits}f}"]
    for term in fit["features"]:
        coef = coefs[term]
        sign = "+" if coef >= 0 else "-"
        pieces.append(f" {sign} {abs(coef):.{digits}f}*{term}")
    return "CampaignPerformance = " + "".join(pieces)


equation = format_equation(final_fit)
print(equation)

test_predictions = predict_from_fit(final_fit, test)
test_export = test_raw.copy()
test_export[TARGET] = test_predictions

pred_csv = OUTPUT_DIR / f"crowdfunding_test_predictions_{RUN_TIMESTAMP}.csv"
pred_xlsx = OUTPUT_DIR / f"crowdfunding_test_predictions_{RUN_TIMESTAMP}.xlsx"
test_export.to_csv(pred_csv, index=False)
test_export.to_excel(pred_xlsx, index=False)

print("Saved prediction CSV:", pred_csv)
print("Saved prediction Excel:", pred_xlsx)
"""
    ),
    md(
        """
## Save Run Logs And Excel-Style Outputs

Run history appends to a CSV so repeated executions can be compared over time. Detailed artifacts for the current run are saved with the timestamp shown at the top of the notebook.
"""
    ),
    code(
        """
spec = {
    "run_timestamp": RUN_TIMESTAMP,
    "train_file": str(TRAIN_FILE),
    "test_file": str(TEST_FILE),
    "holdout_size": holdout_size,
    "validation_fraction": VALIDATION_FRACTION,
    "max_terms": MAX_TERMS,
    "winning_candidate": winning_label,
    "winning_features": winning_features,
    "equation": equation,
    "final_warnings": final_warnings,
    "coefficients": final_fit["coefficients"],
}

spec_json = OUTPUT_DIR / f"selected_model_spec_{RUN_TIMESTAMP}.json"
equation_txt = OUTPUT_DIR / f"selected_equation_{RUN_TIMESTAMP}.txt"
comparison_csv = OUTPUT_DIR / f"candidate_model_comparison_{RUN_TIMESTAMP}.csv"
forward_log_csv = OUTPUT_DIR / f"forward_selection_log_{RUN_TIMESTAMP}.csv"
backward_log_csv = OUTPUT_DIR / f"backward_elimination_log_{RUN_TIMESTAMP}.csv"
excel_output = OUTPUT_DIR / f"final_excel_regression_outputs_{RUN_TIMESTAMP}.xlsx"
run_history_csv = OUTPUT_DIR / "run_history.csv"

spec_json.write_text(json.dumps(spec, indent=2), encoding="utf-8")
equation_txt.write_text(equation + "\\n", encoding="utf-8")
comparison.to_csv(comparison_csv, index=False)
forward_log.to_csv(forward_log_csv, index=False)
backward_log.to_csv(backward_log_csv, index=False)

with pd.ExcelWriter(excel_output, engine="openpyxl") as writer:
    final_fit["regression_statistics"].to_excel(writer, sheet_name="Regression Statistics", index=False)
    final_fit["anova"].to_excel(writer, sheet_name="ANOVA", index=False)
    final_fit["coefficients_table"].to_excel(writer, sheet_name="Coefficients", index=False)
    comparison.to_excel(writer, sheet_name="Model Comparison", index=False)
    forward_log.to_excel(writer, sheet_name="Forward Log", index=False)
    backward_log.to_excel(writer, sheet_name="Backward Log", index=False)
    final_vif.to_excel(writer, sheet_name="VIF", index=False)
    candidate_table.to_excel(writer, sheet_name="Candidate Pool", index=False)

run_summary = {
    "run_timestamp": RUN_TIMESTAMP,
    "winning_candidate": winning_label,
    "term_count": len(winning_features),
    "terms": ", ".join(winning_features),
    "full_train_adjusted_R_squared": final_fit["adjusted_r2"],
    "full_train_R_squared": final_fit["r2"],
    "validation_R_squared": float(comparison.loc[comparison["model"].eq(winning_label), "validation_R_squared"].iloc[0]),
    "validation_RMSE": float(comparison.loc[comparison["model"].eq(winning_label), "validation_RMSE"].iloc[0]),
    "internal_holdout_R_squared": float(comparison.loc[comparison["model"].eq(winning_label), "internal_holdout_R_squared"].iloc[0]),
    "internal_holdout_RMSE": float(comparison.loc[comparison["model"].eq(winning_label), "internal_holdout_RMSE"].iloc[0]),
    "holdout_size": holdout_size,
    "warnings": " | ".join(final_warnings),
}

history_row = pd.DataFrame([run_summary])
if run_history_csv.exists():
    history = pd.read_csv(run_history_csv)
    if "selection_adjusted_R_squared" in history.columns and "full_train_adjusted_R_squared" not in history.columns:
        history["full_train_adjusted_R_squared"] = history["selection_adjusted_R_squared"]
    history = pd.concat([history, history_row], ignore_index=True)
else:
    history = history_row
history.to_csv(run_history_csv, index=False)

print("Saved selected model spec:", spec_json)
print("Saved equation:", equation_txt)
print("Saved comparison:", comparison_csv)
print("Saved final Excel-style regression output:", excel_output)
print("Appended run history:", run_history_csv)
display(history.tail(10))
"""
    ),
    md(
        """
## Updated CSV Design Note

Compared with the earlier workflow, this notebook does not assume that transformed, dummy, or interaction variables must be created from scratch in every case. It first inspects the actual training columns and uses the engineered columns already present in `CrowdfundingTrain.csv`, including `Ln_AdSpend`, `Ln_CampaignGoal`, category dummies, emotion dummies, and Story x Emotion terms. Because the test file does not include those engineered columns, the workflow also includes a reusable feature-preparation function so the same Excel-compatible predictors can be reconstructed before prediction.
"""
    ),
]


def build_notebook() -> dict:
    return {
        "cells": CELLS,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.x",
                "mimetype": "text/x-python",
                "codemirror_mode": {"name": "ipython", "version": 3},
                "pygments_lexer": "ipython3",
                "nbconvert_exporter": "python",
                "file_extension": ".py",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def write_notebook() -> None:
    NOTEBOOK_PATH.write_text(json.dumps(build_notebook(), indent=2), encoding="utf-8")
    print(f"Wrote {NOTEBOOK_PATH}")


def execute_code_cells() -> None:
    namespace = {"__name__": "__main__"}
    old_cwd = Path.cwd()
    os.chdir(ROOT)
    try:
        for index, cell in enumerate(CELLS, start=1):
            if cell["cell_type"] != "code":
                continue
            source = "".join(cell["source"])
            print(f"\\n--- Executing code cell {index} ---")
            exec(compile(source, f"notebook_cell_{index}", "exec"), namespace)
    finally:
        os.chdir(old_cwd)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true", help="Run the generated notebook code cells after writing the notebook.")
    args = parser.parse_args()
    write_notebook()
    if args.execute:
        execute_code_cells()


if __name__ == "__main__":
    main()
