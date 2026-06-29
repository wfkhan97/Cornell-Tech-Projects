import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = ROOT / "crowdfunding_regression_workflow.ipynb"


def md(source):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": source.strip("\n").splitlines(True),
    }


def code(source):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.strip("\n").splitlines(True),
    }


cells = [
    md(
        r"""
# Crowdfunding Regression Model Search

This notebook is designed to help select a strong Excel-compatible multiple regression model for predicting `CampaignPerformance`.

The workflow has two tracks:
- an educated search that uses screening, validation, and controlled feature engineering;
- a constrained brute-force search that logs many model runs and then selects the best one by validation R-squared.

The final model remains a standard linear regression: every feature is a column that can be constructed in Excel, and the final output tables mirror Excel's Regression tool.
"""
    ),
    md(
        r"""
## 1. Setup and User Controls

Edit this cell first. It is the control panel for the notebook.

Statistical idea: if we change many things while searching for a model, it becomes hard to know why a model won. Keeping the knobs in one place makes the search reproducible and easier to explain in the report.
"""
    ),
    code(
        r"""
from pathlib import Path
from itertools import combinations
import json
import math
import time
import warnings

import numpy as np
import pandas as pd

# Optional richer notebook stack. The notebook will still run without SciPy.
try:
    from scipy import stats as scipy_stats
    SCIPY_AVAILABLE = True
except Exception:
    scipy_stats = None
    SCIPY_AVAILABLE = False

try:
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except Exception:
    plt = None
    MATPLOTLIB_AVAILABLE = False


# ---------------------------------------------------------------------------
# Main file settings
# ---------------------------------------------------------------------------
TRAIN_FILE = "CrowdfundingTrain.csv"
TEST_FILE = "CrowdfundingTest.csv"
TARGET = "CampaignPerformance"

# These are intentionally excluded from every model.
LEAKAGE_COLUMNS = ["AmountRaised"]
ID_COLUMNS = ["No."]


# ---------------------------------------------------------------------------
# Reproducibility and validation settings
# ---------------------------------------------------------------------------
RANDOM_SEED = 5010
VALIDATION_FOLDS = 5
VALIDATION_REPEATS = 2


# ---------------------------------------------------------------------------
# Output settings
# ---------------------------------------------------------------------------
RUN_NAME = "run_001"
OUTPUT_ROOT = Path("model_runs") / RUN_NAME
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Search settings
# ---------------------------------------------------------------------------
PRIMARY_METRIC = "validation_r2_mean"
MAX_MODEL_TERMS = 16
MAX_MODEL_TERMS_EDUCATED = MAX_MODEL_TERMS
TOP_MODELS_PER_SIZE = 12
MIN_VALIDATION_R2_GAIN = 0.00005

MAX_BRUTE_FORCE_BLOCKS = 4
MAX_BRUTE_FORCE_MODELS = 1500
ENABLE_AGGRESSIVE_BRUTE_FORCE = False

# Optional post-assignment experimentation. This can become slow.
AGGRESSIVE_MAX_BRUTE_FORCE_BLOCKS = 6
AGGRESSIVE_MAX_BRUTE_FORCE_MODELS = 10000


# ---------------------------------------------------------------------------
# Internal holdout settings
# ---------------------------------------------------------------------------
ENABLE_RANDOM_HOLDOUT_EVALUATION = True
HOLDOUT_MIN_ROWS = 100
HOLDOUT_MAX_ROWS = 250
RUN_TIMESTAMP = pd.Timestamp.now().strftime("%Y-%m-%d_%H-%M-%S")
HOLDOUT_RANDOM_SEED = int(time.time() * 1000000) % (2**32 - 1)


# ---------------------------------------------------------------------------
# Feature choices. These are meant to be edited after you inspect screening.
# ---------------------------------------------------------------------------
REFERENCE_CATEGORIES = {
    "Category": "Education",
    "Emotion": "Hope",
}

RAW_NUMERIC_TERMS = [
    "Duration",
    "PriorCampaigns",
    "PictureCount",
    "WordCount",
    "AdSpend",
    "CampaignGoal",
]

BINARY_TERMS = ["Featured", "Story"]

LOG_TRANSFORM_TERMS = [
    "log1p_Duration",
    "log1p_PriorCampaigns",
    "log1p_PictureCount",
    "log1p_WordCount",
    "log1p_AdSpend",
    "log_CampaignGoal",
]

SQUARED_TERMS = [
    "sq_Duration",
    "sq_PriorCampaigns",
    "sq_PictureCount",
    "sq_WordCount",
    "sq_AdSpend",
    "sq_CampaignGoal",
    "sq_log_CampaignGoal",
]

INTERACTION_TERMS = [
    "Story__x__Emotion_Anger",
    "Story__x__Emotion_Happiness",
    "Story__x__Emotion_Sadness",
    "Story__x__log1p_WordCount",
    "Story__x__Category_Health",
    "Story__x__Category_Politics",
    "Category_Health__x__log_CampaignGoal",
    "Category_Politics__x__log_CampaignGoal",
]

QUADRATIC_BLOCKS = [
    ["Duration", "sq_Duration"],
    ["PriorCampaigns", "sq_PriorCampaigns"],
    ["PictureCount", "sq_PictureCount"],
    ["WordCount", "sq_WordCount"],
    ["AdSpend", "sq_AdSpend"],
    ["CampaignGoal", "sq_CampaignGoal"],
    ["log_CampaignGoal", "sq_log_CampaignGoal"],
]

INTERACTION_BLOCKS = [
    ["Story", "Category_Health", "Category_Politics", "Story__x__Category_Health", "Story__x__Category_Politics"],
    ["Story", "Emotion_Anger", "Emotion_Happiness", "Emotion_Sadness", "Story__x__Emotion_Anger", "Story__x__Emotion_Happiness", "Story__x__Emotion_Sadness"],
    ["Story", "log1p_WordCount", "Story__x__log1p_WordCount"],
    ["Category_Health", "Category_Politics", "log_CampaignGoal", "Category_Health__x__log_CampaignGoal", "Category_Politics__x__log_CampaignGoal"],
]

print(f"SciPy available for exact p-values: {SCIPY_AVAILABLE}")
print(f"Matplotlib available for optional plots: {MATPLOTLIB_AVAILABLE}")
print(f"Outputs will be written to: {OUTPUT_ROOT.resolve()}")
"""
    ),
    md(
        r"""
## 2. Data Loading and Assignment Constraints

This cell loads the training and test files, checks their structure, and enforces the assignment rules.

Statistical idea: `AmountRaised` would leak the answer because `CampaignPerformance` is calculated from amount raised and campaign goal. `No.` is just a row identifier, so using it would not describe the campaign itself and would not be defensible as a predictor.
"""
    ),
    code(
        r"""
def load_data(train_file=TRAIN_FILE, test_file=TEST_FILE):
    train = pd.read_csv(train_file)
    test = pd.read_csv(test_file)

    numeric_columns = [
        "Duration",
        "PriorCampaigns",
        "PictureCount",
        "WordCount",
        "AdSpend",
        "Featured",
        "Story",
        "CampaignGoal",
        TARGET,
    ]

    for df_name, df in [("train", train), ("test", test)]:
        for col in numeric_columns:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        print(f"{df_name}: {df.shape[0]} rows, {df.shape[1]} columns")

    required = set(["Category", "Emotion", TARGET] + RAW_NUMERIC_TERMS + BINARY_TERMS)
    missing_train = sorted(required - set(train.columns))
    missing_test = sorted((required - {TARGET}) - set(test.columns))
    if missing_train:
        raise ValueError(f"Training data is missing required columns: {missing_train}")
    if missing_test:
        raise ValueError(f"Test data is missing required predictor columns: {missing_test}")

    print("\nColumns:")
    print(list(train.columns))
    print("\nMissing values in training data:")
    display(train.isna().sum().to_frame("missing_count"))
    print("\nAssignment exclusions:")
    print(f"- Target: {TARGET}")
    print(f"- Leakage columns excluded: {LEAKAGE_COLUMNS}")
    print(f"- Identifier columns excluded: {ID_COLUMNS}")
    return train, test


train_df, test_df = load_data()
"""
    ),
    md(
        r"""
## 3. Internal Holdout Setup

This cell removes a random subset of the training rows for an internal holdout check on each notebook execution.

Statistical idea: the assignment already gives us a separate test file, but this extra internal holdout helps us see whether the selected specification is stable across repeated runs. If the same variables and similar coefficients keep winning even after a random 100 to 250 row removal, that is evidence that the model is not overly fragile.
"""
    ),
    code(
        r"""
def create_internal_holdout(train, min_rows=HOLDOUT_MIN_ROWS, max_rows=HOLDOUT_MAX_ROWS, seed=HOLDOUT_RANDOM_SEED):
    if not ENABLE_RANDOM_HOLDOUT_EVALUATION:
        return train.copy(), train.iloc[0:0].copy(), {"holdout_size": 0, "seed": seed}

    rng = np.random.default_rng(seed)
    holdout_size = int(rng.integers(min_rows, max_rows + 1))
    holdout_size = min(max(holdout_size, min_rows), len(train) - 1)
    holdout_indices = np.sort(rng.choice(train.index.to_numpy(), size=holdout_size, replace=False))
    holdout_df = train.loc[holdout_indices].copy()
    modeling_df = train.drop(index=holdout_indices).copy()
    metadata = {
        "holdout_size": holdout_size,
        "seed": int(seed),
        "modeling_rows": int(len(modeling_df)),
        "holdout_rows": int(len(holdout_df)),
    }
    return modeling_df, holdout_df, metadata


modeling_train_df, internal_holdout_df, holdout_metadata = create_internal_holdout(train_df)
print(f"Run timestamp: {RUN_TIMESTAMP}")
print(f"Internal holdout seed: {holdout_metadata['seed']}")
print(f"Rows reserved for internal holdout: {holdout_metadata['holdout_rows']}")
print(f"Rows used for model search and estimation: {holdout_metadata['modeling_rows']}")
"""
    ),
    md(
        r"""
## 4. Initial Data Understanding

This cell summarizes distributions and category counts before we build models.

Statistical idea: variable screening starts with the data's shape. Skewed variables may benefit from logs, sparse categories can create unstable estimates, and highly related predictors can cause multicollinearity.
"""
    ),
    code(
        r"""
def describe_initial_data(train):
    numeric_cols = RAW_NUMERIC_TERMS + BINARY_TERMS + [TARGET]
    print("Numeric summary:")
    display(train[numeric_cols].describe(percentiles=[0.01, 0.25, 0.5, 0.75, 0.99]).T)

    print("\nCategorical frequencies:")
    for col in ["Category", "Emotion"]:
        display(train[col].value_counts(dropna=False).to_frame("count"))

    print("\nZero-heavy variables:")
    zero_summary = []
    for col in RAW_NUMERIC_TERMS + BINARY_TERMS:
        zero_summary.append({
            "variable": col,
            "zero_count": int((train[col] == 0).sum()),
            "zero_share": float((train[col] == 0).mean()),
        })
    display(pd.DataFrame(zero_summary).sort_values("zero_share", ascending=False))

    print("\nRelationship check: Featured versus AdSpend")
    featured_ad = pd.crosstab(train["Featured"], train["AdSpend"] > 0, rownames=["Featured"], colnames=["AdSpend > 0"])
    display(featured_ad)
    if (train["Featured"] == (train["AdSpend"] > 0).astype(float)).all():
        print("Note: Featured is perfectly determined by whether AdSpend is positive in this dataset, so Featured x AdSpend-style interactions are redundant and excluded from the default interaction pool.")

    print("\nSimple correlations with the target:")
    corr = train[RAW_NUMERIC_TERMS + BINARY_TERMS + [TARGET]].corr(numeric_only=True)[TARGET].drop(TARGET)
    display(corr.sort_values(key=lambda s: s.abs(), ascending=False).to_frame("correlation_with_target"))


describe_initial_data(train_df)
"""
    ),
    md(
        r"""
## 5. Raw-Data Visualizations and Full 0/1 Indicator Columns

This cell helps you inspect the raw data visually and also creates explicit binary columns for every category and emotion level.

Statistical idea: visual inspection can help you decide whether a straight-line relationship is plausible, whether a log transform might help with skew or diminishing returns, and whether different groups appear to behave differently. The full 0/1 indicator columns are especially helpful for class-style thinking about categories and interactions.

Important note: for exploration we can create all category and emotion indicators. For the actual regression, we still omit one reference level from each group so the model avoids perfect collinearity.
"""
    ),
    code(
        r"""
def categorical_indicator_terms(train, column):
    levels = sorted(train[column].dropna().unique())
    return [f"{column}_{level}" for level in levels]


ALL_CATEGORY_INDICATOR_TERMS = categorical_indicator_terms(train_df, "Category")
ALL_EMOTION_INDICATOR_TERMS = categorical_indicator_terms(train_df, "Emotion")
FULL_INDICATOR_TERMS = ALL_CATEGORY_INDICATOR_TERMS + ALL_EMOTION_INDICATOR_TERMS

exploration_df = train_df.copy()
for term in ALL_CATEGORY_INDICATOR_TERMS:
    level = term.replace("Category_", "", 1)
    exploration_df[term] = (train_df["Category"] == level).astype(int)
for term in ALL_EMOTION_INDICATOR_TERMS:
    level = term.replace("Emotion_", "", 1)
    exploration_df[term] = (train_df["Emotion"] == level).astype(int)

print("Full category and emotion indicator columns:")
print(ALL_CATEGORY_INDICATOR_TERMS + ALL_EMOTION_INDICATOR_TERMS)
display(exploration_df[["Category", "Emotion"] + FULL_INDICATOR_TERMS].head(10))

if MATPLOTLIB_AVAILABLE:
    numeric_to_plot = RAW_NUMERIC_TERMS + [TARGET]
    fig, axes = plt.subplots(3, 3, figsize=(15, 12))
    axes = axes.flatten()
    for ax, col in zip(axes, numeric_to_plot):
        ax.hist(train_df[col], bins=30, color="#4C78A8", alpha=0.85, edgecolor="white")
        ax.set_title(f"Distribution: {col}")
    for ax in axes[len(numeric_to_plot):]:
        ax.axis("off")
    plt.tight_layout()
    plt.show()

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()
    for ax, col in zip(axes, RAW_NUMERIC_TERMS):
        ax.scatter(train_df[col], train_df[TARGET], alpha=0.25, s=12, color="#F58518")
        ax.set_title(f"{col} vs {TARGET}")
        ax.set_xlabel(col)
        ax.set_ylabel(TARGET)
    plt.tight_layout()
    plt.show()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    train_df.boxplot(column=TARGET, by="Category", ax=axes[0])
    axes[0].set_title(f"{TARGET} by Category")
    axes[0].set_xlabel("Category")
    axes[0].set_ylabel(TARGET)
    train_df.boxplot(column=TARGET, by="Emotion", ax=axes[1])
    axes[1].set_title(f"{TARGET} by Emotion")
    axes[1].set_xlabel("Emotion")
    axes[1].set_ylabel(TARGET)
    plt.suptitle("")
    plt.tight_layout()
    plt.show()
else:
    print("Matplotlib is not available in this runtime, so the notebook will fall back to summary tables instead of plots here.")
    print("\nMean target value by category:")
    display(train_df.groupby("Category")[TARGET].agg(["mean", "median", "count"]).sort_values("mean", ascending=False))
    print("\nMean target value by emotion:")
    display(train_df.groupby("Emotion")[TARGET].agg(["mean", "median", "count"]).sort_values("mean", ascending=False))
"""
    ),
    md(
        r"""
## 6. Feature Engineering Design Review

This cell creates a modular feature library. A "term" is one Excel-constructible column, such as a dummy variable, log transform, square, or interaction.

Statistical idea: a linear regression can still represent nonlinear or group-specific patterns if we construct the right columns before fitting it. The model is linear in the coefficients, even if some columns are logs, squares, or interactions.
"""
    ),
    code(
        r"""
def categorical_dummy_terms(train, column, reference):
    levels = sorted(x for x in train[column].dropna().unique() if x != reference)
    return [f"{column}_{level}" for level in levels]


CATEGORY_DUMMY_TERMS = categorical_dummy_terms(train_df, "Category", REFERENCE_CATEGORIES["Category"])
EMOTION_DUMMY_TERMS = categorical_dummy_terms(train_df, "Emotion", REFERENCE_CATEGORIES["Emotion"])
CATEGORICAL_TERMS = CATEGORY_DUMMY_TERMS + EMOTION_DUMMY_TERMS


def base_feature_series(df, term):
    if term in RAW_NUMERIC_TERMS or term in BINARY_TERMS:
        return pd.to_numeric(df[term], errors="coerce").astype(float)

    if term.startswith("Category_"):
        level = term.replace("Category_", "", 1)
        return (df["Category"] == level).astype(float)

    if term.startswith("Emotion_"):
        level = term.replace("Emotion_", "", 1)
        return (df["Emotion"] == level).astype(float)

    if term.startswith("log1p_"):
        raw = term.replace("log1p_", "", 1)
        return np.log1p(pd.to_numeric(df[raw], errors="coerce").astype(float))

    if term == "log_CampaignGoal":
        return np.log(pd.to_numeric(df["CampaignGoal"], errors="coerce").astype(float))

    if term.startswith("sq_log_"):
        raw = term.replace("sq_log_", "", 1)
        log_term = f"log_{raw}"
        return base_feature_series(df, log_term) ** 2

    if term.startswith("sq_"):
        raw = term.replace("sq_", "", 1)
        return pd.to_numeric(df[raw], errors="coerce").astype(float) ** 2

    raise KeyError(f"Unknown base feature term: {term}")


def term_dependencies(term):
    if "__x__" in term:
        left, right = term.split("__x__", 1)
        return expand_terms([left, right])
    if term.startswith("sq_log_"):
        raw = term.replace("sq_log_", "", 1)
        return [f"log_{raw}"]
    if term.startswith("sq_"):
        raw = term.replace("sq_", "", 1)
        return [raw]
    return []


def expand_terms(terms):
    expanded = []
    seen = set()

    def add_term(term):
        for dep in term_dependencies(term):
            add_term(dep)
        if term not in seen:
            expanded.append(term)
            seen.add(term)

    for term in terms:
        add_term(term)
    return expanded


def build_feature_frame(df, terms):
    terms = expand_terms(terms)
    X = pd.DataFrame(index=df.index)

    for term in terms:
        if "__x__" in term:
            left, right = term.split("__x__", 1)
            X[term] = base_feature_series(df, left) * base_feature_series(df, right)
        else:
            X[term] = base_feature_series(df, term)

    if X.isna().any().any():
        missing = X.columns[X.isna().any()].tolist()
        raise ValueError(f"Engineered features contain missing values: {missing}")
    return X.astype(float)


ALL_CANDIDATE_TERMS = (
    RAW_NUMERIC_TERMS
    + BINARY_TERMS
    + CATEGORICAL_TERMS
    + LOG_TRANSFORM_TERMS
    + SQUARED_TERMS
    + INTERACTION_TERMS
)

FEATURE_GROUPS = {
    "full_category_indicators_for_exploration": ALL_CATEGORY_INDICATOR_TERMS,
    "full_emotion_indicators_for_exploration": ALL_EMOTION_INDICATOR_TERMS,
    "raw_numeric": RAW_NUMERIC_TERMS,
    "binary": BINARY_TERMS,
    "category_dummies_for_regression": CATEGORY_DUMMY_TERMS,
    "emotion_dummies_for_regression": EMOTION_DUMMY_TERMS,
    "logs": LOG_TRANSFORM_TERMS,
    "squares": SQUARED_TERMS,
    "interactions": INTERACTION_TERMS,
    "quadratic_blocks": QUADRATIC_BLOCKS,
    "interaction_blocks": INTERACTION_BLOCKS,
}

print("Candidate feature groups:")
for name, terms in FEATURE_GROUPS.items():
    print(f"- {name}: {len(terms)} terms")
    print(f"  {terms}")

print("\nReference levels used for regression coding:")
print(f"- Category baseline: {REFERENCE_CATEGORIES['Category']}")
print(f"- Emotion baseline: {REFERENCE_CATEGORIES['Emotion']}")

print("\nExample feature matrix:")
display(build_feature_frame(train_df.head(), ["Story", "Emotion_Sadness", "Story__x__Emotion_Sadness"]))
"""
    ),
    md(
        r"""
## Regression and Validation Engine

This utility cell fits ordinary least squares, calculates Excel-style statistics, and scores models using validation splits.

Statistical idea: Excel's Regression tool is ordinary least squares. To compare many models efficiently, we reproduce the same calculations in Python, then refit the selected model in a way that can be mirrored in Excel.
"""
    ),
    code(
        r"""
def _betacf(a, b, x, max_iter=200, eps=3e-12):
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < 1e-30:
        d = 1e-30
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _regularized_beta(a, b, x):
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    log_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log1p(-x)
    )
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def t_cdf(x, df):
    if SCIPY_AVAILABLE:
        return float(scipy_stats.t.cdf(x, df))
    if df <= 0:
        return float("nan")
    z = df / (df + x * x)
    ib = _regularized_beta(df / 2.0, 0.5, z)
    return 1.0 - 0.5 * ib if x >= 0 else 0.5 * ib


def t_sf_abs(x, df):
    return max(0.0, min(1.0, 1.0 - t_cdf(abs(x), df)))


def t_ppf(q, df):
    if SCIPY_AVAILABLE:
        return float(scipy_stats.t.ppf(q, df))
    lo, hi = -100.0, 100.0
    for _ in range(120):
        mid = (lo + hi) / 2.0
        if t_cdf(mid, df) < q:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def f_sf(f_value, df_num, df_den):
    if SCIPY_AVAILABLE:
        return float(scipy_stats.f.sf(f_value, df_num, df_den))
    if f_value < 0 or df_num <= 0 or df_den <= 0:
        return float("nan")
    x = df_den / (df_den + df_num * f_value)
    return _regularized_beta(df_den / 2.0, df_num / 2.0, x)


def fit_ols_excel_style(X, y, model_name="model"):
    X = X.copy().astype(float)
    y = pd.Series(y).astype(float)
    n = len(y)
    design = np.column_stack([np.ones(n), X.to_numpy()])
    names = ["Intercept"] + list(X.columns)
    p = len(names)

    if n <= p:
        raise ValueError(f"{model_name}: not enough observations for {p} parameters")

    rank = np.linalg.matrix_rank(design)
    if rank < p:
        raise np.linalg.LinAlgError(f"{model_name}: design matrix is rank deficient")

    beta, *_ = np.linalg.lstsq(design, y.to_numpy(), rcond=None)
    y_hat = design @ beta
    residuals = y.to_numpy() - y_hat

    sse = float(np.sum(residuals ** 2))
    y_centered = y.to_numpy() - float(np.mean(y))
    sst = float(np.sum(y_centered ** 2))
    ssr = max(0.0, sst - sse)

    df_model = p - 1
    df_resid = n - p
    df_total = n - 1
    mse_resid = sse / df_resid
    ms_model = ssr / df_model if df_model > 0 else float("nan")
    f_value = ms_model / mse_resid if df_model > 0 and mse_resid > 0 else float("nan")
    significance_f = f_sf(f_value, df_model, df_resid) if math.isfinite(f_value) else float("nan")

    r2 = 1.0 - sse / sst if sst > 0 else float("nan")
    adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / df_resid if df_resid > 0 else float("nan")
    standard_error = math.sqrt(mse_resid)
    multiple_r = math.sqrt(max(0.0, r2)) if math.isfinite(r2) else float("nan")

    xtx_inv = np.linalg.inv(design.T @ design)
    cov_beta = mse_resid * xtx_inv
    coef_se = np.sqrt(np.diag(cov_beta))
    t_stats = beta / coef_se
    p_values = np.array([2.0 * t_sf_abs(t, df_resid) for t in t_stats])
    t_crit = t_ppf(0.975, df_resid)
    lower_95 = beta - t_crit * coef_se
    upper_95 = beta + t_crit * coef_se

    regression_statistics = pd.DataFrame({
        "Metric": ["Multiple R", "R Square", "Adjusted R Square", "Standard Error", "Observations"],
        "Value": [multiple_r, r2, adj_r2, standard_error, n],
    })

    anova = pd.DataFrame({
        "Source": ["Regression", "Residual", "Total"],
        "df": [df_model, df_resid, df_total],
        "SS": [ssr, sse, sst],
        "MS": [ms_model, mse_resid, ""],
        "F": [f_value, "", ""],
        "Significance F": [significance_f, "", ""],
    })

    equation_components = pd.DataFrame({
        "Variable": names,
        "Coefficients": beta,
        "Standard Error": coef_se,
        "t Stat": t_stats,
        "P-value": p_values,
        "Lower 95%": lower_95,
        "Upper 95%": upper_95,
        "Lower 95.0%": lower_95,
        "Upper 95.0%": upper_95,
    })

    diagnostics = {
        "model_name": model_name,
        "n_terms": len(X.columns),
        "observations": n,
        "multiple_r": multiple_r,
        "r2": r2,
        "adjusted_r2": adj_r2,
        "standard_error": standard_error,
        "f": f_value,
        "significance_f": significance_f,
        "sse": sse,
        "sst": sst,
        "ssr": ssr,
        "df_model": df_model,
        "df_resid": df_resid,
        "condition_number": float(np.linalg.cond(design)),
        "max_p_value_ex_intercept": float(np.nanmax(p_values[1:])) if len(p_values) > 1 else float("nan"),
    }

    return {
        "diagnostics": diagnostics,
        "regression_statistics": regression_statistics,
        "anova": anova,
        "equation_components": equation_components,
        "predictions": y_hat,
        "residuals": residuals,
    }


print("Note: p-values or Significance F displayed as 0.0 are smaller than the numeric precision shown, not literally zero.")


def make_validation_splits(n, folds=VALIDATION_FOLDS, repeats=VALIDATION_REPEATS, seed=RANDOM_SEED):
    rng = np.random.default_rng(seed)
    splits = []
    indices = np.arange(n)
    for repeat in range(repeats):
        shuffled = indices.copy()
        rng.shuffle(shuffled)
        fold_chunks = np.array_split(shuffled, folds)
        for fold_id, valid_idx in enumerate(fold_chunks):
            valid_set = set(valid_idx.tolist())
            train_idx = np.array([idx for idx in shuffled if idx not in valid_set])
            splits.append((train_idx, valid_idx, repeat, fold_id))
    return splits


VALIDATION_SPLITS = make_validation_splits(len(modeling_train_df))


def r2_score(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    sse = float(np.sum((y_true - y_pred) ** 2))
    sst = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return 1.0 - sse / sst if sst > 0 else float("nan")


def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def score_terms_with_validation(terms, train, splits=VALIDATION_SPLITS, model_name="candidate"):
    terms = expand_terms(terms)
    fold_scores = []

    for train_idx, valid_idx, repeat, fold_id in splits:
        train_part = train.iloc[train_idx]
        valid_part = train.iloc[valid_idx]

        X_train = build_feature_frame(train_part, terms)
        y_train = train_part[TARGET]
        X_valid = build_feature_frame(valid_part, terms)
        y_valid = valid_part[TARGET]

        fit = fit_ols_excel_style(X_train, y_train, model_name=model_name)
        beta = fit["equation_components"]["Coefficients"].to_numpy()
        valid_design = np.column_stack([np.ones(len(X_valid)), X_valid.to_numpy()])
        valid_pred = valid_design @ beta

        fold_scores.append({
            "repeat": repeat,
            "fold": fold_id,
            "validation_r2": r2_score(y_valid, valid_pred),
            "validation_rmse": rmse(y_valid, valid_pred),
        })

    fold_df = pd.DataFrame(fold_scores)
    full_X = build_feature_frame(train, terms)
    full_fit = fit_ols_excel_style(full_X, train[TARGET], model_name=model_name)
    diag = full_fit["diagnostics"].copy()
    diag.update({
        "model_name": model_name,
        "terms": "|".join(terms),
        "term_count": len(terms),
        "validation_r2_mean": float(fold_df["validation_r2"].mean()),
        "validation_r2_std": float(fold_df["validation_r2"].std(ddof=1)),
        "validation_rmse_mean": float(fold_df["validation_rmse"].mean()),
        "validation_rmse_std": float(fold_df["validation_rmse"].std(ddof=1)),
    })
    return diag, full_fit, fold_df


def evaluate_model_specs(specs, train, prefix="model"):
    rows = []
    fits = {}
    fold_details = {}

    for i, terms in enumerate(specs, start=1):
        model_name = f"{prefix}_{i:04d}"
        try:
            diag, fit, folds = score_terms_with_validation(terms, train, model_name=model_name)
            diag["spec_index"] = i - 1
            rows.append(diag)
            fits[model_name] = fit
            fold_details[model_name] = folds
        except Exception as exc:
            rows.append({
                "model_name": model_name,
                "spec_index": i - 1,
                "terms": "|".join(expand_terms(terms)),
                "error": str(exc),
            })

    results = pd.DataFrame(rows)
    if PRIMARY_METRIC in results.columns:
        results = results.sort_values(
            [PRIMARY_METRIC, "adjusted_r2", "validation_rmse_mean"],
            ascending=[False, False, True],
        ).reset_index(drop=True)
    return results, fits, fold_details


print(f"Validation design on modeling sample: {VALIDATION_REPEATS} repeats x {VALIDATION_FOLDS} folds = {len(VALIDATION_SPLITS)} validation fits per model")
"""
    ),
    md(
        r"""
## 7. Univariate and Simple Multivariate Screening

This cell evaluates individual predictors and sensible blocks before the larger searches.

Statistical idea: screening is not the final model. It is a disciplined way to learn which terms seem promising, which signs make sense, and which variables are weak before we spend time searching combinations.
"""
    ),
    code(
        r"""
screening_specs = []
screening_labels = []

for term in ALL_CANDIDATE_TERMS:
    screening_specs.append([term])
    screening_labels.append(term)

screening_specs.extend([
    CATEGORY_DUMMY_TERMS,
    EMOTION_DUMMY_TERMS,
    RAW_NUMERIC_TERMS,
    BINARY_TERMS,
    RAW_NUMERIC_TERMS + BINARY_TERMS,
    RAW_NUMERIC_TERMS + BINARY_TERMS + CATEGORICAL_TERMS,
])
screening_labels.extend([
    "all_category_dummies",
    "all_emotion_dummies",
    "all_raw_numeric",
    "all_binary",
    "raw_numeric_plus_binary",
    "raw_numeric_binary_categoricals",
])

screening_results, screening_fits, screening_folds = evaluate_model_specs(screening_specs, modeling_train_df, prefix="screen")
screening_results["screening_label"] = screening_results["spec_index"].map(dict(enumerate(screening_labels)))

columns_to_show = [
    "screening_label",
    "term_count",
    "validation_r2_mean",
    "validation_rmse_mean",
    "r2",
    "adjusted_r2",
    "significance_f",
    "max_p_value_ex_intercept",
    "condition_number",
    "terms",
    "error",
]
display(screening_results[[c for c in columns_to_show if c in screening_results.columns]].head(30))

screening_results.to_csv(OUTPUT_ROOT / "screening_results.csv", index=False)
print(f"Saved screening results to {OUTPUT_ROOT / 'screening_results.csv'}")
"""
    ),
    md(
        r"""
## 8. Diagnostics for Nonlinear Terms

This cell compares raw, transformed, and quadratic versions of the numeric predictors in a class-friendly sequence.

Statistical idea: a raw term assumes a straight-line relationship. A log term can capture diminishing marginal effects or reduce right-skew. A quadratic specification uses both `X` and `X^2`, which lets the fitted line bend into a U-shape or an inverted U-shape.
"""
    ),
    code(
        r"""
nonlinear_specs = []
nonlinear_labels = []
nonlinear_families = []

for raw in RAW_NUMERIC_TERMS:
    related = [raw]
    log_term = f"log1p_{raw}"
    if raw == "CampaignGoal":
        log_term = "log_CampaignGoal"
    sq_term = f"sq_{raw}"
    nonlinear_specs.append(related)
    nonlinear_labels.append(f"{raw}: raw only")
    nonlinear_families.append(raw)
    if log_term in ALL_CANDIDATE_TERMS:
        nonlinear_specs.append([log_term])
        nonlinear_labels.append(f"{raw}: log version")
        nonlinear_families.append(raw)
    if sq_term in ALL_CANDIDATE_TERMS:
        nonlinear_specs.append([raw, sq_term])
        nonlinear_labels.append(f"{raw}: raw + square")
        nonlinear_families.append(raw)

nonlinear_results, nonlinear_fits, nonlinear_folds = evaluate_model_specs(nonlinear_specs, modeling_train_df, prefix="nonlinear")
nonlinear_results["diagnostic_family"] = nonlinear_results["spec_index"].map(dict(enumerate(nonlinear_families)))
nonlinear_results["diagnostic_label"] = nonlinear_results["spec_index"].map(dict(enumerate(nonlinear_labels)))

display(
    nonlinear_results[
        [
            "diagnostic_family",
            "diagnostic_label",
            "term_count",
            "validation_r2_mean",
            "validation_rmse_mean",
            "r2",
            "adjusted_r2",
            "significance_f",
            "terms",
        ]
    ].sort_values(["diagnostic_family", "validation_r2_mean"], ascending=[True, False])
)

display(
    nonlinear_results.sort_values("validation_r2_mean", ascending=False).head(20)[
        [
            "diagnostic_family",
            "diagnostic_label",
            "validation_r2_mean",
            "validation_rmse_mean",
            "adjusted_r2",
            "terms",
        ]
    ]
)

nonlinear_results.to_csv(OUTPUT_ROOT / "nonlinear_diagnostic_results.csv", index=False)
print(f"Saved nonlinear diagnostic results to {OUTPUT_ROOT / 'nonlinear_diagnostic_results.csv'}")
"""
    ),
    md(
        r"""
## 9. Interaction Screening

This cell explicitly screens interaction blocks before the main search begins.

Statistical idea: an interaction says that the effect of one variable depends on the level of another variable. In class terms, `Story`, `Category_Health`, `Category_Politics`, `Story x Health`, and `Story x Politics` let the value of storytelling differ by category rather than forcing one common effect.
"""
    ),
    code(
        r"""
interaction_screening_specs = INTERACTION_BLOCKS
interaction_screening_labels = [
    "Story x Category",
    "Story x Emotion",
    "Story x log(WordCount)",
    "Category x log(CampaignGoal)",
]

interaction_results, interaction_fits, interaction_folds = evaluate_model_specs(
    interaction_screening_specs,
    modeling_train_df,
    prefix="interaction",
)
interaction_results["interaction_label"] = interaction_results["spec_index"].map(dict(enumerate(interaction_screening_labels)))

display(
    interaction_results[
        [
            "interaction_label",
            "term_count",
            "validation_r2_mean",
            "validation_rmse_mean",
            "adjusted_r2",
            "significance_f",
            "terms",
        ]
    ].sort_values("validation_r2_mean", ascending=False)
)

interaction_results.to_csv(OUTPUT_ROOT / "interaction_screening_results.csv", index=False)
print(f"Saved interaction screening results to {OUTPUT_ROOT / 'interaction_screening_results.csv'}")
"""
    ),
    md(
        r"""
## 10. Validation Framework and Approved Search Pool

This cell defines the model scoring rule and the approved terms/blocks used by the educated and brute-force searches.

Statistical idea: the assignment is scored on prediction, so validation R-squared is the primary criterion. Adjusted R-squared and p-values are still useful diagnostics, but they should not overrule better out-of-sample performance.
"""
    ),
    code(
        r"""
# Edit these lists after reviewing the screening and diagnostic outputs above.
APPROVED_TERMS_FOR_EDUCATED_SEARCH = expand_terms(
    [
        "Story",
        "Featured",
        "AdSpend",
        "log1p_AdSpend",
        "PriorCampaigns",
        "log1p_PriorCampaigns",
        "PictureCount",
        "log1p_PictureCount",
        "WordCount",
        "log1p_WordCount",
        "CampaignGoal",
        "sq_CampaignGoal",
        "log_CampaignGoal",
        "sq_log_CampaignGoal",
    ]
    + CATEGORICAL_TERMS
    + [
        "Story__x__Emotion_Anger",
        "Story__x__Emotion_Happiness",
        "Story__x__Emotion_Sadness",
        "Story__x__log1p_WordCount",
        "Story__x__Category_Health",
        "Story__x__Category_Politics",
    ]
)

# Blocks are grouped so nonlinear and interaction terms enter in report-friendly sets.
BRUTE_FORCE_BLOCKS = [
    ["Story"],
    ["Featured"],
    ["AdSpend"],
    ["log1p_AdSpend"],
    ["PriorCampaigns"],
    ["log1p_PriorCampaigns"],
    ["PictureCount"],
    ["log1p_PictureCount"],
    ["WordCount"],
    ["log1p_WordCount"],
    ["CampaignGoal"],
    ["CampaignGoal", "sq_CampaignGoal"],
    ["log_CampaignGoal", "sq_log_CampaignGoal"],
    CATEGORY_DUMMY_TERMS,
    EMOTION_DUMMY_TERMS,
    ["Story", "Category_Health", "Category_Politics", "Story__x__Category_Health", "Story__x__Category_Politics"],
    ["Story", "Emotion_Anger", "Emotion_Happiness", "Emotion_Sadness", "Story__x__Emotion_Anger", "Story__x__Emotion_Happiness", "Story__x__Emotion_Sadness"],
    ["Story", "log1p_WordCount", "Story__x__log1p_WordCount"],
    ["Category_Health", "Category_Politics", "log_CampaignGoal", "Category_Health__x__log_CampaignGoal", "Category_Politics__x__log_CampaignGoal"],
]

AGGRESSIVE_EXTRA_BLOCKS = [
    ["Duration", "sq_Duration"],
    ["PriorCampaigns", "sq_PriorCampaigns"],
    ["PictureCount", "sq_PictureCount"],
    ["WordCount", "sq_WordCount"],
    ["AdSpend", "sq_AdSpend"],
]

if ENABLE_AGGRESSIVE_BRUTE_FORCE:
    BRUTE_FORCE_BLOCKS = BRUTE_FORCE_BLOCKS + AGGRESSIVE_EXTRA_BLOCKS
    active_max_blocks = AGGRESSIVE_MAX_BRUTE_FORCE_BLOCKS
    active_max_models = AGGRESSIVE_MAX_BRUTE_FORCE_MODELS
else:
    active_max_blocks = MAX_BRUTE_FORCE_BLOCKS
    active_max_models = MAX_BRUTE_FORCE_MODELS

print("Primary ranking rule:")
print("1. Highest validation R-squared")
print("2. Higher adjusted R-squared")
print("3. Lower validation RMSE")
print("4. Review coefficient stability and interpretability")

print(f"\nApproved educated-search terms: {len(APPROVED_TERMS_FOR_EDUCATED_SEARCH)}")
print(APPROVED_TERMS_FOR_EDUCATED_SEARCH)
print("\nQuadratic blocks:")
for block in QUADRATIC_BLOCKS:
    print(block)
print("\nInteraction blocks:")
for block in INTERACTION_BLOCKS:
    print(block)
print(f"\nBrute-force blocks: {len(BRUTE_FORCE_BLOCKS)}")
for i, block in enumerate(BRUTE_FORCE_BLOCKS, start=1):
    print(f"{i:02d}. {block}")
"""
    ),
    md(
        r"""
## 11. Educated Search

This is the main assignment-grade model search. It builds models step by step, keeps the strongest candidates at each size, and enforces the hierarchy rules automatically.

Statistical idea: forward search is a practical compromise. It does not pretend to test every possible regression, but it systematically explores strong additions while controlling complexity and overfitting risk.
"""
    ),
    code(
        r"""
def canonical_terms(terms):
    term_order = {term: i for i, term in enumerate(ALL_CANDIDATE_TERMS)}
    return tuple(sorted(expand_terms(terms), key=lambda term: term_order.get(term, 9999)))


def educated_forward_search(train):
    current_specs = [tuple()]
    seen = {tuple()}
    all_rows = []
    all_fits = {}

    for size in range(1, MAX_MODEL_TERMS_EDUCATED + 1):
        candidate_specs = []
        for spec in current_specs:
            for term in APPROVED_TERMS_FOR_EDUCATED_SEARCH:
                new_spec = canonical_terms(list(spec) + [term])
                if len(new_spec) > MAX_MODEL_TERMS:
                    continue
                if new_spec in seen:
                    continue
                seen.add(new_spec)
                candidate_specs.append(list(new_spec))

        if not candidate_specs:
            break

        results, fits, _ = evaluate_model_specs(candidate_specs, train, prefix=f"educated_size_{size}")
        valid_results = results[results.get("error").isna() if "error" in results.columns else [True] * len(results)].copy()
        if valid_results.empty:
            continue

        top = valid_results.head(TOP_MODELS_PER_SIZE)
        best_score = float(top.iloc[0][PRIMARY_METRIC])
        prior_best = (
            float(pd.concat(all_rows, ignore_index=True)[PRIMARY_METRIC].max())
            if all_rows
            else float("-inf")
        )

        valid_results["search_size"] = size
        all_rows.append(valid_results)
        all_fits.update(fits)

        current_specs = [tuple(row["terms"].split("|")) for _, row in top.iterrows()]

        print(f"Size {size}: evaluated {len(candidate_specs)} specs; best validation R2 = {best_score:.5f}")

        if size > 1 and best_score < prior_best + MIN_VALIDATION_R2_GAIN:
            print("Stopping because larger models are not improving validation performance meaningfully.")
            break

    if all_rows:
        final_results = pd.concat(all_rows, ignore_index=True).sort_values(
            [PRIMARY_METRIC, "adjusted_r2", "validation_rmse_mean"],
            ascending=[False, False, True],
        ).reset_index(drop=True)
    else:
        final_results = pd.DataFrame()

    return final_results, all_fits


start = time.time()
educated_results, educated_fits = educated_forward_search(modeling_train_df)
elapsed = time.time() - start

display(educated_results.head(20))
educated_results.to_csv(OUTPUT_ROOT / "educated_search_results.csv", index=False)
print(f"Educated search finished in {elapsed:.1f} seconds")
print(f"Saved educated search results to {OUTPUT_ROOT / 'educated_search_results.csv'}")
"""
    ),
    md(
        r"""
## 12. Brute-Force Search and Logging

This second-to-last modeling cell tests combinations of approved blocks and logs every successful model run.

Statistical idea: brute force is useful as a robustness check, but it can overfit if it is too broad. The default version searches constrained blocks chosen from the earlier screening work. Aggressive mode is available for experimentation after the assignment.
"""
    ),
    code(
        r"""
def make_brute_force_specs(blocks, max_blocks, max_models):
    specs = []
    seen = set()

    for block_count in range(1, max_blocks + 1):
        for block_combo in combinations(range(len(blocks)), block_count):
            terms = []
            for idx in block_combo:
                terms.extend(blocks[idx])
            expanded = canonical_terms(terms)
            if not expanded or expanded in seen:
                continue
            if len(expanded) > MAX_MODEL_TERMS:
                continue
            seen.add(expanded)
            specs.append(list(expanded))
            if len(specs) >= max_models:
                return specs
    return specs


def export_model_tables(run_dir, model_name, terms, fit, fold_df):
    model_dir = run_dir / model_name
    model_dir.mkdir(parents=True, exist_ok=True)
    with open(model_dir / "terms.json", "w") as f:
        json.dump({"model_name": model_name, "terms": terms}, f, indent=2)
    fit["regression_statistics"].to_csv(model_dir / "regression_statistics.csv", index=False)
    fit["anova"].to_csv(model_dir / "anova.csv", index=False)
    fit["equation_components"].to_csv(model_dir / "equation_components.csv", index=False)
    fold_df.to_csv(model_dir / "validation_folds.csv", index=False)


brute_dir = OUTPUT_ROOT / "brute_force"
brute_dir.mkdir(parents=True, exist_ok=True)

brute_specs = make_brute_force_specs(BRUTE_FORCE_BLOCKS, active_max_blocks, active_max_models)
print(f"Prepared {len(brute_specs)} brute-force specifications")

brute_rows = []
brute_fits = {}
brute_fold_details = {}
start = time.time()

for i, terms in enumerate(brute_specs, start=1):
    model_name = f"brute_{i:05d}"
    try:
        diag, fit, fold_df = score_terms_with_validation(terms, modeling_train_df, model_name=model_name)
        brute_rows.append(diag)
        brute_fits[model_name] = fit
        brute_fold_details[model_name] = fold_df
        export_model_tables(brute_dir, model_name, expand_terms(terms), fit, fold_df)
    except Exception as exc:
        brute_rows.append({
            "model_name": model_name,
            "terms": "|".join(expand_terms(terms)),
            "error": str(exc),
        })

    if i % 100 == 0:
        print(f"Completed {i} / {len(brute_specs)} brute-force models")

brute_results = pd.DataFrame(brute_rows)
if PRIMARY_METRIC in brute_results.columns:
    brute_results = brute_results.sort_values(
        [PRIMARY_METRIC, "adjusted_r2", "validation_rmse_mean"],
        ascending=[False, False, True],
    ).reset_index(drop=True)

brute_results.to_csv(brute_dir / "brute_force_summary.csv", index=False)

elapsed = time.time() - start
print(f"Brute-force search finished in {elapsed:.1f} seconds")
print(f"Saved brute-force summary to {brute_dir / 'brute_force_summary.csv'}")
display(brute_results.head(20))
"""
    ),
    md(
        r"""
## 13. Final Model Selection, Excel Tables, and Test Predictions

This final cell reads the logged brute-force results, selects the winner by validation R-squared, refits it on all training data, exports Excel-style regression tables, and creates the test prediction file.

Statistical idea: after selection, the final model should be estimated on the full training data so it uses all available information. The test file is used only at the end to generate predictions.
"""
    ),
    code(
        r"""
def select_final_model(results_path):
    results = pd.read_csv(results_path)
    valid = results[results.get("error").isna() if "error" in results.columns else [True] * len(results)].copy()
    if valid.empty:
        raise ValueError("No valid brute-force models were found.")
    if "term_count" in valid.columns:
        valid = valid[valid["term_count"] <= MAX_MODEL_TERMS].copy()
    if valid.empty:
        raise ValueError("No valid brute-force models met the maximum variable limit.")
    valid = valid.sort_values(
        [PRIMARY_METRIC, "adjusted_r2", "validation_rmse_mean"],
        ascending=[False, False, True],
    ).reset_index(drop=True)
    return valid.iloc[0], valid


def equation_string_from_fit(fit):
    eq = fit["equation_components"].copy()
    pieces = [f"{eq.iloc[0]['Coefficients']:.6f}"]
    for _, row in eq.iloc[1:].iterrows():
        coef = float(row["Coefficients"])
        sign = "+" if coef >= 0 else "-"
        pieces.append(f" {sign} {abs(coef):.6f}*{row['Variable']}")
    return "CampaignPerformance = " + "".join(pieces)


def evaluate_on_holdout(terms, fit, holdout_df):
    if holdout_df.empty:
        return {"internal_holdout_r2": np.nan, "internal_holdout_rmse": np.nan}
    X_holdout = build_feature_frame(holdout_df, terms)
    holdout_design = np.column_stack([np.ones(len(X_holdout)), X_holdout.to_numpy()])
    coef = fit["equation_components"]["Coefficients"].to_numpy()
    preds = holdout_design @ coef
    return {
        "internal_holdout_r2": r2_score(holdout_df[TARGET], preds),
        "internal_holdout_rmse": rmse(holdout_df[TARGET], preds),
    }


def append_run_history(history_path, record):
    history_df = pd.DataFrame([record])
    if history_path.exists():
        history_df.to_csv(history_path, mode="a", header=False, index=False)
    else:
        history_df.to_csv(history_path, index=False)


summary_path = OUTPUT_ROOT / "brute_force" / "brute_force_summary.csv"
winner, ranked_brute = select_final_model(summary_path)
final_terms = winner["terms"].split("|")

print("Winning model:")
print(winner["model_name"])
print("\nTerms:")
for term in final_terms:
    print(f"- {term}")

print("\nWhy it won:")
print(
    f"The model had the highest validation R-squared among valid brute-force candidates "
    f"({winner[PRIMARY_METRIC]:.5f}), with validation RMSE {winner['validation_rmse_mean']:.5f} "
    f"and full-training adjusted R-squared {winner['adjusted_r2']:.5f}."
)

modeling_X_train = build_feature_frame(modeling_train_df, final_terms)
modeling_fit = fit_ols_excel_style(modeling_X_train, modeling_train_df[TARGET], model_name="final_selected_model_modeling_sample")
holdout_metrics = evaluate_on_holdout(final_terms, modeling_fit, internal_holdout_df)

final_X_train = build_feature_frame(train_df, final_terms)
final_fit = fit_ols_excel_style(final_X_train, train_df[TARGET], model_name="final_selected_model_full_train")

print("\nInternal holdout performance")
print(f"Holdout rows: {holdout_metadata['holdout_rows']}")
print(f"Internal holdout R-squared: {holdout_metrics['internal_holdout_r2']:.5f}")
print(f"Internal holdout RMSE: {holdout_metrics['internal_holdout_rmse']:.5f}")

print("\nRegression Statistics")
display(final_fit["regression_statistics"])

print("\nANOVA")
display(final_fit["anova"])

print("\nEquation Components")
display(final_fit["equation_components"])

final_X_test = build_feature_frame(test_df, final_terms)
coef = final_fit["equation_components"]["Coefficients"].to_numpy()
test_design = np.column_stack([np.ones(len(final_X_test)), final_X_test.to_numpy()])
test_predictions = test_design @ coef

prediction_df = test_df.copy()
prediction_df[TARGET] = test_predictions

final_dir = OUTPUT_ROOT / "final_model"
final_dir.mkdir(parents=True, exist_ok=True)

prediction_path = final_dir / "CrowdfundingTest_predictions.csv"
prediction_df.to_csv(prediction_path, index=False)

with pd.ExcelWriter(final_dir / "final_regression_tables.xlsx") as writer:
    final_fit["regression_statistics"].to_excel(writer, sheet_name="Regression Statistics", index=False)
    final_fit["anova"].to_excel(writer, sheet_name="ANOVA", index=False)
    final_fit["equation_components"].to_excel(writer, sheet_name="Equation Components", index=False)
    ranked_brute.head(100).to_excel(writer, sheet_name="Top Models", index=False)

with open(final_dir / "final_model_terms.json", "w") as f:
    json.dump({"terms": final_terms}, f, indent=2)

equation_text = equation_string_from_fit(final_fit)
with open(final_dir / "final_equation.txt", "w") as f:
    f.write(equation_text + "\n")

history_record = {
    "run_timestamp": RUN_TIMESTAMP,
    "run_name": RUN_NAME,
    "holdout_seed": holdout_metadata["seed"],
    "holdout_rows": holdout_metadata["holdout_rows"],
    "modeling_rows": holdout_metadata["modeling_rows"],
    "max_model_terms": MAX_MODEL_TERMS,
    "winning_model_name": winner["model_name"],
    "winning_terms": "|".join(final_terms),
    "term_count": len(final_terms),
    "validation_r2_mean": winner[PRIMARY_METRIC],
    "validation_rmse_mean": winner["validation_rmse_mean"],
    "internal_holdout_r2": holdout_metrics["internal_holdout_r2"],
    "internal_holdout_rmse": holdout_metrics["internal_holdout_rmse"],
    "full_train_r2": final_fit["diagnostics"]["r2"],
    "full_train_adjusted_r2": final_fit["diagnostics"]["adjusted_r2"],
    "equation": equation_text,
    "output_dir": str(final_dir),
}
history_path = OUTPUT_ROOT.parent / "model_run_history.csv"
append_run_history(history_path, history_record)

report_summary = (
    "We selected the final linear regression model using repeated cross-validation on a reduced modeling sample from the training data. "
    "Candidate models were restricted to variables and engineered terms that can be recreated in Excel, "
    "including dummy variables, log transforms, squared terms, and selected interactions. "
    f"The winning model was chosen primarily by validation R-squared ({winner[PRIMARY_METRIC]:.5f}), "
    f"with adjusted R-squared ({winner['adjusted_r2']:.5f}), validation RMSE "
    f"({winner['validation_rmse_mean']:.5f}), and internal holdout R-squared "
    f"({holdout_metrics['internal_holdout_r2']:.5f}) used as supporting diagnostics. "
    "The winning specification was then refit on all 3,000 training observations and applied to the 1,000 test observations."
)

print("\nReport-friendly summary:")
print(report_summary)
print("\nFinal equation:")
print(equation_text)
print(f"\nSaved predictions to: {prediction_path}")
print(f"Saved final Excel regression tables to: {final_dir / 'final_regression_tables.xlsx'}")
print(f"Appended run history to: {history_path}")
"""
    ),
]


notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.11",
        },
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}


NOTEBOOK_PATH.write_text(json.dumps(notebook, indent=2) + "\n")
print(f"Wrote {NOTEBOOK_PATH}")
