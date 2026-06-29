#!/usr/bin/env python3
"""Exhaustive best-subset regressions over numeric CSV columns.

This script answers the follow-up request to find the best 5-, 6-, ..., 15-
predictor equations using CrowdfundingTrain.csv as-is. It treats every directly
numeric CSV column except CampaignPerformance as eligible.
"""

from __future__ import annotations

import itertools
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
TRAIN_FILE = ROOT / "CrowdfundingTrain.csv"
OUT_DIR = ROOT / "exhaustive_csv_variable_models"
TARGET = "CampaignPerformance"
MANUAL_EXCLUDED_PREDICTORS = {"No.", "AmountRaised"}
REQUESTED_SIZES = list(range(5, 16))


@dataclass
class SearchResult:
    k: int
    total_combinations: int
    skipped_known_collinear: int
    skipped_singular: int
    evaluated_full_rank: int
    best_terms: list[str]
    best_sse: float
    best_r2: float
    best_adjusted_r2: float
    elapsed_seconds: float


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


def compute_bitmask(combo: tuple[int, ...]) -> int:
    mask = 0
    for idx in combo:
        mask |= 1 << idx
    return mask


def has_known_collinearity(mask: int, known_collinear_masks: list[int]) -> bool:
    return any((mask & collinear_mask) == collinear_mask for collinear_mask in known_collinear_masks)


def search_best_for_k(
    k: int,
    candidate_names: list[str],
    gram: np.ndarray,
    xy: np.ndarray,
    yty: float,
    sst: float,
    n_obs: int,
    known_collinear_masks: list[int],
) -> SearchResult:
    start = time.time()
    p = len(candidate_names)
    best_sse = math.inf
    best_combo: tuple[int, ...] | None = None
    total = math.comb(p, k)
    skipped_known = 0
    skipped_singular = 0
    evaluated = 0

    for combo in itertools.combinations(range(p), k):
        mask = compute_bitmask(combo)
        if has_known_collinearity(mask, known_collinear_masks):
            skipped_known += 1
            continue

        idx = np.array((0,) + tuple(i + 1 for i in combo), dtype=int)
        g = gram[np.ix_(idx, idx)]
        h = xy[idx]
        try:
            beta = np.linalg.solve(g, h)
        except np.linalg.LinAlgError:
            skipped_singular += 1
            continue
        if not np.all(np.isfinite(beta)):
            skipped_singular += 1
            continue

        sse = float(yty - beta @ h)
        if sse < -1e-8:
            skipped_singular += 1
            continue
        sse = max(0.0, sse)
        evaluated += 1
        if sse < best_sse:
            best_sse = sse
            best_combo = combo

    if best_combo is None:
        raise RuntimeError(f"No full-rank model found for k={k}.")

    r2 = 1.0 - best_sse / sst
    adj_r2 = 1.0 - (1.0 - r2) * (n_obs - 1) / (n_obs - k - 1)
    return SearchResult(
        k=k,
        total_combinations=total,
        skipped_known_collinear=skipped_known,
        skipped_singular=skipped_singular,
        evaluated_full_rank=evaluated,
        best_terms=[candidate_names[i] for i in best_combo],
        best_sse=best_sse,
        best_r2=r2,
        best_adjusted_r2=adj_r2,
        elapsed_seconds=time.time() - start,
    )


def fit_excel_style(df: pd.DataFrame, terms: list[str]) -> dict[str, pd.DataFrame | float | np.ndarray]:
    clean = df[[TARGET] + terms].apply(pd.to_numeric, errors="coerce").dropna()
    y = clean[TARGET].to_numpy(dtype=float)
    x_body = clean[terms].to_numpy(dtype=float)
    x = np.column_stack([np.ones(len(clean)), x_body])
    n = len(clean)
    k = len(terms)
    coef = np.linalg.solve(x.T @ x, x.T @ y)
    pred = x @ coef
    resid = y - pred
    sse = float(np.sum(resid**2))
    sst = float(np.sum((y - y.mean()) ** 2))
    ssr = sst - sse
    df_reg = k
    df_resid = n - k - 1
    df_total = n - 1
    mse = sse / df_resid
    msr = ssr / df_reg
    f_stat = msr / mse
    r2 = 1.0 - sse / sst
    adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / df_resid
    std_error = math.sqrt(mse)
    rmse = math.sqrt(sse / n)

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
            "Value": [math.sqrt(max(r2, 0.0)), r2, adj_r2, std_error, n],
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
            "Coefficient": coef,
            "Standard Error": se,
            "t Stat": t_stat,
            "P-value": p_values,
            "Lower 95%": lower,
            "Upper 95%": upper,
        }
    )
    return {
        "coef": coef,
        "regression_statistics": reg_stats,
        "anova": anova,
        "coefficients": coef_table,
        "r2": r2,
        "adjusted_r2": adj_r2,
        "standard_error": std_error,
        "rmse": rmse,
    }


def vif_table(df: pd.DataFrame, terms: list[str]) -> pd.DataFrame:
    if len(terms) <= 1:
        return pd.DataFrame({"Term": terms, "VIF": [1.0], "Auxiliary R Square": [0.0]})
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


def equation(terms: list[str], coef: np.ndarray, digits: int = 10) -> str:
    pieces = [f"{coef[0]:.{digits}f}"]
    for term, value in zip(terms, coef[1:]):
        sign = "+" if value >= 0 else "-"
        pieces.append(f" {sign} {abs(value):.{digits}f}*{term}")
    return "CampaignPerformance = " + "".join(pieces)


def format_cell(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return ""
        if abs(value) >= 1e6 or (0 < abs(value) < 1e-4):
            return f"{value:.6e}"
        return f"{value:.6f}"
    return str(value)


def dataframe_to_markdown(df: pd.DataFrame) -> str:
    headers = [str(c) for c in df.columns]
    rows = [[format_cell(value) for value in row] for row in df.to_numpy(dtype=object)]
    widths = []
    for idx, header in enumerate(headers):
        widths.append(max(len(header), *(len(row[idx]) for row in rows)))
    header_line = "| " + " | ".join(header.ljust(widths[idx]) for idx, header in enumerate(headers)) + " |"
    separator = "| " + " | ".join("-" * widths[idx] for idx in range(len(headers))) + " |"
    body = [
        "| " + " | ".join(row[idx].ljust(widths[idx]) for idx in range(len(headers))) + " |"
        for row in rows
    ]
    return "\n".join([header_line, separator, *body])


def write_model_markdown(
    path: Path,
    result: SearchResult,
    fit: dict[str, pd.DataFrame | float | np.ndarray],
    vif: pd.DataFrame,
    eligible: list[str],
    excluded: list[str],
) -> None:
    coef_table = fit["coefficients"]
    assert isinstance(coef_table, pd.DataFrame)
    reg_stats = fit["regression_statistics"]
    assert isinstance(reg_stats, pd.DataFrame)
    anova = fit["anova"]
    assert isinstance(anova, pd.DataFrame)
    coef = fit["coef"]
    assert isinstance(coef, np.ndarray)

    text = [
        f"# Best {result.k}-Variable Regression Model",
        "",
        "## Search Definition",
        "",
        f"- Source data: `{TRAIN_FILE.name}`",
        f"- Dependent variable: `{TARGET}`",
        "- Candidate pool: every directly numeric CSV column except the dependent variable and the user-excluded `No.` and `AmountRaised` columns.",
        "- Non-numeric raw labels (`Category`, `Emotion`) are not directly estimable in Excel's Regression tool; their CSV dummy columns were eligible.",
        "- This follows the follow-up clarification to avoid using both `No.` and `AmountRaised`.",
        "- Objective: highest in-sample R-squared. For a fixed number of predictors, this gives the same ranking as adjusted R-squared.",
        "- Perfectly collinear combinations were considered and skipped when the design was not full rank.",
        "",
        "## Exhaustive Search Audit",
        "",
        f"- Requested predictor count: {result.k}",
        f"- Total combinations checked for this size: {result.total_combinations:,}",
        f"- Full-rank combinations evaluated: {result.evaluated_full_rank:,}",
        f"- Known dummy-trap combinations skipped before solving: {result.skipped_known_collinear:,}",
        f"- Other singular combinations skipped: {result.skipped_singular:,}",
        f"- Search time: {result.elapsed_seconds:.2f} seconds",
        "",
        "## Selected Variables",
        "",
    ]
    text.extend([f"{idx}. `{term}`" for idx, term in enumerate(result.best_terms, start=1)])
    text.extend(
        [
            "",
            "## Fit Summary",
            "",
            dataframe_to_markdown(reg_stats),
            "",
            "## Equation",
            "",
            f"`{equation(result.best_terms, coef)}`",
            "",
            "## Coefficients",
            "",
            dataframe_to_markdown(coef_table),
            "",
            "## ANOVA",
            "",
            dataframe_to_markdown(anova.fillna("")),
            "",
            "## VIF Diagnostics",
            "",
            dataframe_to_markdown(vif),
            "",
            "## Eligible Numeric Predictors",
            "",
            ", ".join(f"`{name}`" for name in eligible),
            "",
            "## Excluded Direct Columns",
            "",
            ", ".join(f"`{name}`" for name in excluded),
            "",
        ]
    )
    path.write_text("\n".join(text), encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(TRAIN_FILE)

    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    eligible = [
        c
        for c in numeric_cols
        if c != TARGET and c not in MANUAL_EXCLUDED_PREDICTORS and df[c].nunique(dropna=True) > 1
    ]
    excluded = [c for c in df.columns if c not in eligible]

    x_body = df[eligible].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    y = pd.to_numeric(df[TARGET], errors="coerce").to_numpy(dtype=float)
    if np.isnan(x_body).any() or np.isnan(y).any():
        raise ValueError("Missing numeric values detected; this script expects complete numeric columns.")

    x_full = np.column_stack([np.ones(len(df)), x_body])
    gram = x_full.T @ x_full
    xy = x_full.T @ y
    yty = float(y @ y)
    sst = float(np.sum((y - y.mean()) ** 2))

    name_to_idx = {name: idx for idx, name in enumerate(eligible)}
    known_collinear_sets = [
        ["Category_Politics", "Category_Education", "Category_Health"],
        ["Emotion_Anger", "Emotion_Happiness", "Emotion_Hope", "Emotion_Sadness"],
        ["Story", "Story_Anger", "Story_Happiness", "Story_Hope", "Story_Sadness"],
    ]
    known_collinear_masks = []
    for names in known_collinear_sets:
        if all(name in name_to_idx for name in names):
            mask = 0
            for name in names:
                mask |= 1 << name_to_idx[name]
            known_collinear_masks.append(mask)

    all_results: list[SearchResult] = []
    summary_rows = []
    print(f"Eligible predictors ({len(eligible)}): {eligible}")
    print(f"Requested sizes: {REQUESTED_SIZES}")

    for k in REQUESTED_SIZES:
        print(f"Searching k={k}...")
        result = search_best_for_k(k, eligible, gram, xy, yty, sst, len(df), known_collinear_masks)
        all_results.append(result)
        fit = fit_excel_style(df, result.best_terms)
        vif = vif_table(df, result.best_terms)

        model_prefix = OUT_DIR / f"best_{k:02d}_variables"
        write_model_markdown(model_prefix.with_suffix(".md"), result, fit, vif, eligible, excluded)
        assert isinstance(fit["coefficients"], pd.DataFrame)
        assert isinstance(fit["regression_statistics"], pd.DataFrame)
        assert isinstance(fit["anova"], pd.DataFrame)
        fit["coefficients"].to_csv(OUT_DIR / f"best_{k:02d}_coefficients.csv", index=False)
        fit["regression_statistics"].to_csv(OUT_DIR / f"best_{k:02d}_regression_statistics.csv", index=False)
        fit["anova"].to_csv(OUT_DIR / f"best_{k:02d}_anova.csv", index=False)
        vif.to_csv(OUT_DIR / f"best_{k:02d}_vif.csv", index=False)
        (OUT_DIR / f"best_{k:02d}_equation.txt").write_text(
            equation(result.best_terms, fit["coef"]) + "\n", encoding="utf-8"
        )

        summary_rows.append(
            {
                "Predictor Count": k,
                "R Square": fit["r2"],
                "Adjusted R Square": fit["adjusted_r2"],
                "Standard Error": fit["standard_error"],
                "RMSE": fit["rmse"],
                "Max VIF": float(vif["VIF"].max()),
                "Total Combinations": result.total_combinations,
                "Full-Rank Evaluated": result.evaluated_full_rank,
                "Known Collinear Skipped": result.skipped_known_collinear,
                "Other Singular Skipped": result.skipped_singular,
                "Elapsed Seconds": result.elapsed_seconds,
                "Terms": ", ".join(result.best_terms),
                "Equation File": f"best_{k:02d}_equation.txt",
                "Explanation File": f"best_{k:02d}_variables.md",
            }
        )
        print(
            f"k={k}: adj R2={fit['adjusted_r2']:.8f}, R2={fit['r2']:.8f}, "
            f"terms={result.best_terms}"
        )

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUT_DIR / "best_models_summary.csv", index=False)

    audit = {
        "source_file": str(TRAIN_FILE),
        "rows": int(len(df)),
        "columns": list(df.columns),
        "eligible_numeric_predictors": eligible,
        "excluded_direct_columns": excluded,
        "target": TARGET,
        "manual_excluded_predictors": sorted(MANUAL_EXCLUDED_PREDICTORS),
        "requested_sizes": REQUESTED_SIZES,
        "selection_metric": "highest in-sample R Square; equivalent to highest adjusted R Square within each fixed predictor count",
        "known_collinear_sets_skipped": known_collinear_sets,
        "results": [result.__dict__ for result in all_results],
    }
    (OUT_DIR / "search_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    readme = [
        "# Exhaustive CSV Variable Regression Search",
        "",
        "This folder contains the best ordinary least-squares model for each requested predictor count from 5 through 15.",
        "",
        "## Eligibility Rule",
        "",
        f"The search used every directly numeric column in `{TRAIN_FILE.name}` except `{TARGET}`, `No.`, and `AmountRaised` as an eligible predictor. The raw text columns `Category` and `Emotion` are not directly estimable in Excel's Regression tool, but the CSV already contains their dummy variables and those dummies were included in the exhaustive search.",
        "",
        "## How To Read The Files",
        "",
        "- `best_models_summary.csv`: one-row summary for each model size.",
        "- `best_05_variables.md` through `best_15_variables.md`: dedicated explanation files with search audit, selected terms, equation, regression output, ANOVA, and VIF diagnostics.",
        "- `best_XX_coefficients.csv`, `best_XX_regression_statistics.csv`, `best_XX_anova.csv`, and `best_XX_vif.csv`: machine-readable tables for each size.",
        "- `search_audit.json`: full eligibility and search metadata.",
        "",
        "## Important Caveat",
        "",
        "`No.` and `AmountRaised` were excluded per the follow-up instruction. Among the remaining directly numeric CSV predictors, the search is exhaustive for each requested model size.",
        "",
    ]
    (OUT_DIR / "README.md").write_text("\n".join(readme), encoding="utf-8")
    print(f"Done. Outputs saved in {OUT_DIR}")


if __name__ == "__main__":
    main()
