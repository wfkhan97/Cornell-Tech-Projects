#!/usr/bin/env python3
"""Final reproducible modeling workflow for Team Assignment 2.

The script uses only pandas and numpy for the model search/output. The final
model is ordinary least squares with Excel-compatible constructed predictors.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
TRAIN_FILE = ROOT / "CrowdfundingTrain.csv"
TEST_FILE = ROOT / "CrowdfundingTest.csv"
OUT_DIR = ROOT / "deliverables"
TARGET = "CampaignPerformance"

FINAL_TERMS = [
    "Duration",
    "PriorCampaigns",
    "PictureCount",
    "log1p_WordCount",
    "WordCount_z_sq",
    "log1p_AdSpend",
    "Category_Health",
    "Category_Politics",
    "Emotion_Anger",
    "Emotion_Happiness",
    "Emotion_Sadness",
    "Story",
    "Story_x_Category_Health",
    "Story_x_Category_Politics",
    "Category_Health_x_log1p_AdSpend",
    "Emotion_Happiness_x_log1p_AdSpend",
]

COMPARISON_MODELS = {
    "Forward selection stable candidate": [
        "Duration",
        "PictureCount",
        "log1p_WordCount",
        "WordCount_z_sq",
        "log1p_AdSpend",
        "Category_Health",
        "Category_Politics",
        "Emotion_Anger",
        "Emotion_Happiness",
        "Emotion_Sadness",
        "Story",
        "Story_x_Category_Health",
        "Story_x_Category_Politics",
        "Story_x_Emotion_Sadness",
        "Category_Health_x_Emotion_Anger",
        "Emotion_Happiness_x_log1p_AdSpend",
    ],
    "Final VIF-constrained local model": FINAL_TERMS,
    "Backward elimination high-adjusted-R2 candidate": [
        "Duration",
        "PictureCount",
        "WordCount",
        "log1p_WordCount",
        "log1p_AdSpend",
        "Category_Health",
        "Emotion_Anger",
        "Emotion_Happiness",
        "Emotion_Sadness",
        "Story",
        "Story_x_Category_Health",
        "Story_x_Category_Politics",
        "Story_x_log1p_WordCount",
        "Category_Politics_x_PriorCampaigns",
        "Category_Politics_x_log_CampaignGoal",
        "Emotion_Happiness_x_log1p_AdSpend",
    ],
    "Brute-force core interaction model": [
        "Story",
        "Category_Health",
        "Category_Politics",
        "Emotion_Anger",
        "Emotion_Happiness",
        "Emotion_Sadness",
        "log1p_AdSpend",
        "Story_x_Category_Health",
        "Story_x_Category_Politics",
    ],
    "Practical 16-term benchmark": [
        "PriorCampaigns",
        "PictureCount",
        "WordCount",
        "Story",
        "Category_Health",
        "Category_Politics",
        "Emotion_Anger",
        "Emotion_Happiness",
        "Emotion_Sadness",
        "log1p_PictureCount",
        "log1p_WordCount",
        "log1p_AdSpend",
        "Story_x_Emotion_Happiness",
        "Story_x_log1p_WordCount",
        "Story_x_Category_Health",
        "Story_x_Category_Politics",
    ],
}


def prepare_features(df: pd.DataFrame, params: dict[str, float] | None = None) -> tuple[pd.DataFrame, dict[str, float]]:
    out = df.copy()
    out["AdSpend_num"] = pd.to_numeric(out["AdSpend"], errors="coerce")
    out["WordCount_num"] = pd.to_numeric(out["WordCount"], errors="coerce")
    out["CampaignGoal_num"] = pd.to_numeric(out["CampaignGoal"], errors="coerce")

    if params is None:
        params = {
            "word_mean": float(out["WordCount_num"].mean()),
            "word_std_pop": float(out["WordCount_num"].std(ddof=0)),
        }

    for category in ["Education", "Health", "Politics"]:
        out[f"Category_{category}"] = (out["Category"].astype(str) == category).astype(int)
    for emotion in ["Hope", "Anger", "Happiness", "Sadness"]:
        out[f"Emotion_{emotion}"] = (out["Emotion"].astype(str) == emotion).astype(int)

    out["log1p_AdSpend"] = np.log1p(out["AdSpend_num"])
    out["log1p_WordCount"] = np.log1p(out["WordCount_num"])
    out["log1p_PictureCount"] = np.log1p(pd.to_numeric(out["PictureCount"], errors="coerce"))
    out["log_CampaignGoal"] = np.log(out["CampaignGoal_num"])
    out["WordCount_z_sq"] = ((out["WordCount_num"] - params["word_mean"]) / params["word_std_pop"]) ** 2

    for category in ["Health", "Politics"]:
        out[f"Story_x_Category_{category}"] = out["Story"] * out[f"Category_{category}"]
        out[f"Category_{category}_x_log1p_AdSpend"] = out[f"Category_{category}"] * out["log1p_AdSpend"]
    for emotion in ["Anger", "Happiness", "Sadness"]:
        out[f"Story_x_Emotion_{emotion}"] = out["Story"] * out[f"Emotion_{emotion}"]
        out[f"Emotion_{emotion}_x_log1p_AdSpend"] = out[f"Emotion_{emotion}"] * out["log1p_AdSpend"]
    out["Story_x_log1p_WordCount"] = out["Story"] * out["log1p_WordCount"]
    out["Category_Politics_x_PriorCampaigns"] = out["Category_Politics"] * out["PriorCampaigns"]
    out["Category_Politics_x_log_CampaignGoal"] = out["Category_Politics"] * out["log_CampaignGoal"]
    out["Category_Health_x_Emotion_Anger"] = out["Category_Health"] * out["Emotion_Anger"]

    return out, params


def _betacf(a: float, b: float, x: float) -> float:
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


def regularized_betainc(a: float, b: float, x: float) -> float:
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log1p(-x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def t_cdf(t_value: float, df: int) -> float:
    x = df / (df + t_value * t_value)
    ib = regularized_betainc(df / 2.0, 0.5, x)
    return 1.0 - 0.5 * ib if t_value >= 0 else 0.5 * ib


def t_p_value(t_value: float, df: int) -> float:
    return max(0.0, min(1.0, 2.0 * (1.0 - t_cdf(abs(float(t_value)), df))))


def f_survival(f_value: float, df_num: int, df_den: int) -> float:
    x = (df_num * f_value) / (df_num * f_value + df_den)
    return max(0.0, min(1.0, 1.0 - regularized_betainc(df_num / 2.0, df_den / 2.0, x)))


def t_critical_975(df: int) -> float:
    lo, hi = 0.0, 50.0
    for _ in range(100):
        mid = (lo + hi) / 2.0
        if t_cdf(mid, df) < 0.975:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def fit_ols(df: pd.DataFrame, terms: list[str]) -> dict:
    clean = df[[TARGET] + terms].apply(pd.to_numeric, errors="coerce").dropna()
    y = clean[TARGET].to_numpy(dtype=float)
    x_body = clean[terms].to_numpy(dtype=float) if terms else np.empty((len(clean), 0))
    x = np.column_stack([np.ones(len(clean)), x_body])
    coef, *_ = np.linalg.lstsq(x, y, rcond=None)
    pred = x @ coef
    resid = y - pred

    n = len(y)
    p = len(terms)
    df_reg = p
    df_resid = n - p - 1
    df_total = n - 1
    sse = float(np.sum(resid**2))
    sst = float(np.sum((y - y.mean()) ** 2))
    ssr = float(sst - sse)
    mse = sse / df_resid
    msr = ssr / df_reg if df_reg else np.nan
    f_stat = msr / mse if df_reg else np.nan
    r2 = 1.0 - sse / sst
    adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / df_resid
    standard_error = math.sqrt(mse)

    xtx_inv = np.linalg.inv(x.T @ x)
    se = np.sqrt(np.maximum(np.diag(mse * xtx_inv), 0))
    t_stat = coef / se
    p_values = [t_p_value(v, df_resid) for v in t_stat]
    tcrit = t_critical_975(df_resid)
    lower = coef - tcrit * se
    upper = coef + tcrit * se

    reg_stats = pd.DataFrame(
        {
            "Metric": ["Multiple R", "R Square", "Adjusted R Square", "Standard Error", "Observations"],
            "Value": [math.sqrt(max(r2, 0.0)), r2, adj_r2, standard_error, n],
        }
    )
    anova = pd.DataFrame(
        {
            "Source": ["Regression", "Residual", "Total"],
            "df": [df_reg, df_resid, df_total],
            "SS": [ssr, sse, sst],
            "MS": [msr, mse, np.nan],
            "F": [f_stat, np.nan, np.nan],
            "Significance F": [f_survival(f_stat, df_reg, df_resid), np.nan, np.nan],
        }
    )
    coef_table = pd.DataFrame(
        {
            "Term": ["Intercept"] + terms,
            "Coefficients": coef,
            "Standard Error": se,
            "t Stat": t_stat,
            "P-value": p_values,
            "Lower 95%": lower,
            "Upper 95%": upper,
            "Lower 95.0%": lower,
            "Upper 95.0%": upper,
        }
    )
    return {
        "terms": terms,
        "coef": coef,
        "regression_statistics": reg_stats,
        "anova": anova,
        "coefficients": coef_table,
        "r2": r2,
        "adjusted_r2": adj_r2,
        "standard_error": standard_error,
        "rmse_insample": math.sqrt(sse / n),
        "n": n,
    }


def predict(df: pd.DataFrame, fit: dict) -> np.ndarray:
    x_body = df[fit["terms"]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    x = np.column_stack([np.ones(len(df)), x_body])
    return x @ fit["coef"]


def max_vif_table(df: pd.DataFrame, terms: list[str]) -> pd.DataFrame:
    x = df[terms].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    rows = []
    for idx, term in enumerate(terms):
        y = x[:, idx]
        others = np.delete(x, idx, axis=1)
        design = np.column_stack([np.ones(len(y)), others])
        coef, *_ = np.linalg.lstsq(design, y, rcond=None)
        pred = design @ coef
        sse = float(np.sum((y - pred) ** 2))
        sst = float(np.sum((y - y.mean()) ** 2))
        r2 = 1.0 - sse / sst if sst > 0 else np.nan
        vif = math.inf if r2 >= 0.999999 else 1.0 / (1.0 - r2)
        rows.append({"Term": term, "VIF": vif, "Auxiliary R Square": r2})
    return pd.DataFrame(rows).sort_values("VIF", ascending=False)


def validation_summary(df: pd.DataFrame, models: dict[str, list[str]], seed: int = 20260626) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = len(df)
    splits = []
    for _ in range(120):
        idx = np.arange(n)
        rng.shuffle(idx)
        splits.append((idx[600:], idx[:600]))

    rows = []
    for name, terms in models.items():
        full_fit = fit_ols(df, terms)
        val_r2 = []
        val_rmse = []
        for train_idx, val_idx in splits:
            split_fit = fit_ols(df.iloc[train_idx].copy(), terms)
            actual = df.iloc[val_idx][TARGET].to_numpy(dtype=float)
            pred = predict(df.iloc[val_idx], split_fit)
            sse = float(np.sum((actual - pred) ** 2))
            sst = float(np.sum((actual - actual.mean()) ** 2))
            val_r2.append(1.0 - sse / sst)
            val_rmse.append(math.sqrt(sse / len(actual)))
        vif = max_vif_table(df, terms)
        rows.append(
            {
                "Model": name,
                "Predictor Count": len(terms),
                "Full Train R Square": full_fit["r2"],
                "Full Train Adjusted R Square": full_fit["adjusted_r2"],
                "Full Train RMSE": full_fit["rmse_insample"],
                "Validation R Square Mean": float(np.mean(val_r2)),
                "Validation R Square Std": float(np.std(val_r2)),
                "Validation R Square P10": float(np.quantile(val_r2, 0.10)),
                "Validation RMSE Mean": float(np.mean(val_rmse)),
                "Max VIF": float(vif["VIF"].max()),
                "Decision": "Selected" if name == "Final VIF-constrained local model" else "Comparator",
                "Terms": ", ".join(terms),
            }
        )
    return pd.DataFrame(rows)


def make_equation(fit: dict, digits: int = 10) -> str:
    pieces = [f"{fit['coef'][0]:.{digits}f}"]
    for term, value in zip(fit["terms"], fit["coef"][1:]):
        sign = "+" if value >= 0 else "-"
        pieces.append(f" {sign} {abs(value):.{digits}f}*{term}")
    return "CampaignPerformance = " + "".join(pieces)


def clean_json_value(value):
    if isinstance(value, dict):
        return {key: clean_json_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [clean_json_value(item) for item in value]
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def write_report(
    path: Path,
    fit: dict,
    equation: str,
    comparison: pd.DataFrame,
    params: dict[str, float],
    vif: pd.DataFrame,
) -> None:
    selected = comparison.loc[comparison["Model"].eq("Final VIF-constrained local model")].iloc[0]
    brute = comparison.loc[comparison["Model"].eq("Brute-force core interaction model")].iloc[0]
    backward = comparison.loc[comparison["Model"].eq("Backward elimination high-adjusted-R2 candidate")].iloc[0]
    forward = comparison.loc[comparison["Model"].eq("Forward selection stable candidate")].iloc[0]

    text = f"""# Team Assignment 2 Report Draft

## Approach

I used the training data to build an Excel-compatible multiple linear regression for `CampaignPerformance`, excluding `AmountRaised` because it is unavailable in the test file. Following the Class 7 guidance, I treated this as a model-selection horse race: I created omitted-baseline dummies for category and emotion, added nonlinear transformations (`LN(AdSpend+1)`, `LN(WordCount+1)`, and a centered squared word-count term), and tested sensible interactions involving story format, category, emotion, and ad spend. The omitted baselines are Education for category and Hope for emotion, so the final model avoids dummy traps.

Model selection used adjusted R-squared as the primary in-sample criterion, then checked repeated 80/20 validation splits and VIF diagnostics to avoid unstable specifications. A backward-elimination candidate achieved slightly higher adjusted R-squared ({backward['Full Train Adjusted R Square']:.4f}) but had severe collinearity (max VIF {backward['Max VIF']:.1f}) caused by a story-by-log-word-count term, so I rejected it. The final model keeps the strong predictive structure while keeping max VIF low ({vif['VIF'].max():.2f}).

## Final Selected Model

The selected 16-predictor model has R-squared {fit['r2']:.4f}, adjusted R-squared {fit['adjusted_r2']:.4f}, and in-sample RMSE {fit['rmse_insample']:.4f}. Across 120 repeated validation splits, it averaged validation R-squared {selected['Validation R Square Mean']:.4f}, compared with {forward['Validation R Square Mean']:.4f} for the stable forward-selection candidate and {brute['Validation R Square Mean']:.4f} for the smaller brute-force core interaction model.

Constructed variables:

- `log1p_AdSpend = LN(AdSpend + 1)`
- `log1p_WordCount = LN(WordCount + 1)`
- `WordCount_z_sq = ((WordCount - {params['word_mean']:.10f}) / {params['word_std_pop']:.10f})^2`
- `Category_Health` and `Category_Politics`, with Education omitted
- `Emotion_Anger`, `Emotion_Happiness`, and `Emotion_Sadness`, with Hope omitted
- interaction terms equal to the product of their component variables

Final equation:

`{equation}`

## Model Comparison

Forward selection produced a stable 16-term model with adjusted R-squared {forward['Full Train Adjusted R Square']:.4f}. Local swaps under the same hierarchy and VIF rules improved it to adjusted R-squared {fit['adjusted_r2']:.4f}. Backward elimination was useful as a stress test but selected an unstable high-VIF specification, so I treated that as a warning rather than the final answer. The brute-force/core-interaction model was simpler and very stable, but its adjusted R-squared ({brute['Full Train Adjusted R Square']:.4f}) was meaningfully lower than the selected model.

I refit the final model on all 3,000 training observations and applied the same transformations to the 1,000 test observations before replacing the `CampaignPerformance` question marks with predictions.
"""
    path.write_text(text, encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train_raw = pd.read_csv(TRAIN_FILE)
    test_raw = pd.read_csv(TEST_FILE)
    train, params = prepare_features(train_raw)
    test, _ = prepare_features(test_raw, params)

    final_fit = fit_ols(train, FINAL_TERMS)
    equation = make_equation(final_fit)
    vif = max_vif_table(train, FINAL_TERMS)
    comparison = validation_summary(train, COMPARISON_MODELS)

    predictions = predict(test, final_fit)
    test_predictions = test_raw.copy()
    test_predictions[TARGET] = predictions

    construction = pd.DataFrame(
        [
            {"Variable": "log1p_AdSpend", "Excel formula": "=LN(AdSpend+1)", "Notes": "Diminishing returns to ad spend"},
            {"Variable": "log1p_WordCount", "Excel formula": "=LN(WordCount+1)", "Notes": "Diminishing returns to longer descriptions"},
            {
                "Variable": "WordCount_z_sq",
                "Excel formula": f'=((WordCount-{params["word_mean"]:.10f})/{params["word_std_pop"]:.10f})^2',
                "Notes": "Centered squared term using training mean and population standard deviation",
            },
            {"Variable": "Category_Health", "Excel formula": '=--(Category="Health")', "Notes": "Education is omitted baseline"},
            {"Variable": "Category_Politics", "Excel formula": '=--(Category="Politics")', "Notes": "Education is omitted baseline"},
            {"Variable": "Emotion_Anger", "Excel formula": '=--(Emotion="Anger")', "Notes": "Hope is omitted baseline"},
            {"Variable": "Emotion_Happiness", "Excel formula": '=--(Emotion="Happiness")', "Notes": "Hope is omitted baseline"},
            {"Variable": "Emotion_Sadness", "Excel formula": '=--(Emotion="Sadness")', "Notes": "Hope is omitted baseline"},
            {"Variable": "Story_x_Category_Health", "Excel formula": "=Story*Category_Health", "Notes": "Story effect difference for Health"},
            {"Variable": "Story_x_Category_Politics", "Excel formula": "=Story*Category_Politics", "Notes": "Story effect difference for Politics"},
            {"Variable": "Category_Health_x_log1p_AdSpend", "Excel formula": "=Category_Health*log1p_AdSpend", "Notes": "Ad spend slope difference for Health"},
            {"Variable": "Emotion_Happiness_x_log1p_AdSpend", "Excel formula": "=Emotion_Happiness*log1p_AdSpend", "Notes": "Ad spend slope difference for Happiness"},
        ]
    )

    spec = {
        "target": TARGET,
        "excluded": ["AmountRaised", "No."],
        "predictor_count": len(FINAL_TERMS),
        "terms": FINAL_TERMS,
        "baselines": {"Category": "Education", "Emotion": "Hope"},
        "word_count_mean": params["word_mean"],
        "word_count_std_pop": params["word_std_pop"],
        "r_square": final_fit["r2"],
        "adjusted_r_square": final_fit["adjusted_r2"],
        "standard_error": final_fit["standard_error"],
        "rmse_insample": final_fit["rmse_insample"],
        "max_vif": float(vif["VIF"].max()),
        "equation": equation,
        "coefficients": dict(zip(["Intercept"] + FINAL_TERMS, final_fit["coef"])),
    }

    final_fit["regression_statistics"].to_csv(OUT_DIR / "final_regression_statistics.csv", index=False)
    final_fit["anova"].to_csv(OUT_DIR / "final_anova.csv", index=False)
    final_fit["coefficients"].to_csv(OUT_DIR / "final_coefficients.csv", index=False)
    vif.to_csv(OUT_DIR / "final_vif.csv", index=False)
    comparison.to_csv(OUT_DIR / "model_comparison_log.csv", index=False)
    construction.to_csv(OUT_DIR / "variable_construction.csv", index=False)
    test_predictions.to_csv(OUT_DIR / "CrowdfundingTest_predictions.csv", index=False)
    (OUT_DIR / "final_equation.txt").write_text(equation + "\n", encoding="utf-8")
    (OUT_DIR / "final_model_spec.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
    workbook_tables = clean_json_value(
        {
            "summary": spec,
            "regression_statistics": final_fit["regression_statistics"].to_dict(orient="records"),
            "anova": final_fit["anova"].where(pd.notna(final_fit["anova"]), None).to_dict(orient="records"),
            "coefficients": final_fit["coefficients"].to_dict(orient="records"),
            "vif": vif.to_dict(orient="records"),
            "model_comparison": comparison.to_dict(orient="records"),
            "variable_construction": construction.to_dict(orient="records"),
            "predictions": test_predictions.where(pd.notna(test_predictions), None).to_dict(orient="records"),
        }
    )
    (OUT_DIR / "workbook_tables.json").write_text(
        json.dumps(
            workbook_tables,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    write_report(OUT_DIR / "final_report_draft.md", final_fit, equation, comparison, params, vif)

    print(json.dumps(spec, indent=2))
    print(f"Wrote deliverables to {OUT_DIR}")


if __name__ == "__main__":
    main()
