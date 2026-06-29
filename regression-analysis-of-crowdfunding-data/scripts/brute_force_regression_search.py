#!/usr/bin/env python3
"""Brute-force Excel-compatible OLS model search for CrowdfundingTrain.csv.

This script deliberately does not use forward selection or backward elimination.
It exhaustively evaluates valid combinations of 5 through 12 predictors from the
updated training file's Excel-compatible candidate pool.

Only pandas, numpy, and openpyxl are required.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


TARGET = "CampaignPerformance"
ID_COLS = {"No."}
EXCLUDED = ID_COLS | {TARGET, "AmountRaised"}

# Baselines are excluded so Excel's Regression tool will not hit dummy traps.
BASELINE_DUMMIES = {
    "Category_Health",
    "Emotion_Hope",
    "Story_Hope",
}


def prepare_excel_compatible_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create engineered columns that may exist in train but not in test."""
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


def classify_column(df: pd.DataFrame, col: str) -> str:
    vals = set(pd.Series(df[col].dropna().unique()).tolist())
    is_binary = len(vals) <= 2 and vals.issubset({0, 1, 0.0, 1.0})
    if col.startswith("Ln_"):
        return "transformed"
    if col.startswith("Category_") or col.startswith("Emotion_"):
        return "categorical_dummy"
    if "_" in col and is_binary:
        return "interaction_style"
    if is_binary:
        return "binary"
    return "numeric"


def build_candidate_pool(df: pd.DataFrame) -> list[str]:
    numeric_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c not in EXCLUDED]
    candidates = [c for c in numeric_cols if c not in BASELINE_DUMMIES]
    candidates = [c for c in candidates if df[c].nunique(dropna=True) > 1]

    preferred_order = [
        "Duration", "PriorCampaigns", "PictureCount", "WordCount",
        "AdSpend", "Ln_AdSpend", "Featured", "Story",
        "CampaignGoal", "Ln_CampaignGoal",
        "Category_Education", "Category_Politics",
        "Emotion_Anger", "Emotion_Happiness", "Emotion_Sadness",
        "Story_Anger", "Story_Happiness", "Story_Sadness",
    ]
    ordered = [c for c in preferred_order if c in candidates]
    ordered += [c for c in candidates if c not in ordered]
    return ordered


def make_splits(n_rows: int, seed: int | None, validation_frac: float, holdout_size: int | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    all_idx = np.arange(n_rows)
    if holdout_size is None:
        holdout_size = int(rng.integers(100, 251))
    holdout_idx = rng.choice(all_idx, size=holdout_size, replace=False)
    holdout_mask = np.zeros(n_rows, dtype=bool)
    holdout_mask[holdout_idx] = True

    search_idx = all_idx[~holdout_mask]
    val_size = max(1, int(round(len(search_idx) * validation_frac)))
    val_idx = rng.choice(search_idx, size=val_size, replace=False)
    val_mask = np.zeros(n_rows, dtype=bool)
    val_mask[val_idx] = True

    selection_idx = all_idx[~holdout_mask & ~val_mask]
    return selection_idx, val_idx, holdout_idx


def standardization_condition_number(X_body: np.ndarray) -> float:
    if X_body.shape[1] == 0:
        return 1.0
    scales = X_body.std(axis=0)
    if np.any(scales == 0):
        return math.inf
    z = (X_body - X_body.mean(axis=0)) / scales
    X = np.column_stack([np.ones(len(z)), z])
    return float(np.linalg.cond(X))


def fit_ols(X_body: np.ndarray, y: np.ndarray) -> dict:
    X = np.column_stack([np.ones(len(X_body)), X_body])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    yhat = X @ coef
    resid = y - yhat
    sse = float(np.sum(resid**2))
    sst = float(np.sum((y - y.mean()) ** 2))
    n = len(y)
    p = X_body.shape[1]
    df_resid = n - p - 1
    r2 = 1.0 - sse / sst if sst > 0 else np.nan
    adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / df_resid if df_resid > 0 and np.isfinite(r2) else np.nan
    rmse = math.sqrt(float(np.mean(resid**2)))
    standard_error = math.sqrt(sse / df_resid) if df_resid > 0 else np.nan
    return {
        "coef": coef,
        "r2": r2,
        "adj_r2": adj_r2,
        "rmse": rmse,
        "standard_error": standard_error,
        "sse": sse,
        "sst": sst,
        "df_resid": df_resid,
    }


def score_predictions(coef: np.ndarray, X_body: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    X = np.column_stack([np.ones(len(X_body)), X_body])
    pred = X @ coef
    resid = y - pred
    sse = float(np.sum(resid**2))
    sst = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - sse / sst if sst > 0 else np.nan
    rmse = math.sqrt(float(np.mean(resid**2)))
    return r2, rmse


def coefficient_table(X_body: np.ndarray, y: np.ndarray, terms: list[str], coef: np.ndarray) -> pd.DataFrame:
    X = np.column_stack([np.ones(len(X_body)), X_body])
    n = len(y)
    p = len(terms)
    df_resid = n - p - 1
    resid = y - X @ coef
    mse = float(np.sum(resid**2)) / df_resid
    xtx = X.T @ X
    try:
        xtx_inv = np.linalg.inv(xtx)
    except np.linalg.LinAlgError:
        xtx_inv = np.linalg.pinv(xtx)
    se = np.sqrt(np.maximum(np.diag(mse * xtx_inv), 0))
    t_stat = coef / se
    return pd.DataFrame({
        "Term": ["Intercept"] + terms,
        "Coefficient": coef,
        "Standard Error": se,
        "t Stat": t_stat,
    })


def regression_statistics(X_body: np.ndarray, y: np.ndarray, fit: dict) -> pd.DataFrame:
    n = len(y)
    p = X_body.shape[1]
    return pd.DataFrame({
        "Metric": ["Multiple R", "R Square", "Adjusted R Square", "Standard Error", "Observations", "Term Count"],
        "Value": [
            math.sqrt(max(fit["r2"], 0.0)),
            fit["r2"],
            fit["adj_r2"],
            fit["standard_error"],
            n,
            p,
        ],
    })


def make_equation(terms: list[str], coef: np.ndarray, digits: int = 8) -> str:
    pieces = [f"{coef[0]:.{digits}f}"]
    for term, value in zip(terms, coef[1:]):
        sign = "+" if value >= 0 else "-"
        pieces.append(f" {sign} {abs(value):.{digits}f}*{term}")
    return "CampaignPerformance = " + "".join(pieces)


def max_vif(X_body: np.ndarray) -> float:
    if X_body.shape[1] <= 1:
        return 1.0
    values = []
    for i in range(X_body.shape[1]):
        y = X_body[:, i]
        others = np.delete(X_body, i, axis=1)
        fit = fit_ols(others, y)
        r2 = fit["r2"]
        if r2 >= 0.999999:
            return math.inf
        values.append(1.0 / (1.0 - r2))
    return float(max(values))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Brute-force 5- to 12-variable OLS search.")
    parser.add_argument("--train-file", default="CrowdfundingTrain.csv")
    parser.add_argument("--test-file", default="CrowdfundingTest.csv")
    parser.add_argument("--output-dir", default="model_runs/brute_force_search")
    parser.add_argument("--min-size", type=int, default=5)
    parser.add_argument("--max-size", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20260625)
    parser.add_argument("--holdout-size", type=int, default=None)
    parser.add_argument("--validation-frac", type=float, default=0.20)
    parser.add_argument("--max-condition", type=float, default=100.0, help="Skip combinations with standardized condition number above this value.")
    parser.add_argument("--max-pair-corr", type=float, default=0.999, help="Skip combinations containing near-duplicate predictors.")
    parser.add_argument("--corr-floor", type=float, default=0.0, help="Optional univariate absolute-correlation floor for candidates. Default keeps all candidates.")
    parser.add_argument("--metric", choices=["validation_r2", "holdout_r2", "selection_adj_r2"], default="validation_r2")
    parser.add_argument("--top-n", type=int, default=250)
    parser.add_argument("--write-all-results", action="store_true", help="Write every evaluated combination, not just the top models.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    start = time.time()
    root = Path.cwd()
    train_file = Path(args.train_file)
    if not train_file.is_absolute():
        train_file = root / train_file

    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = root / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    run_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    train_raw = pd.read_csv(train_file)
    train = prepare_excel_compatible_features(train_raw)

    candidates = build_candidate_pool(train)
    candidate_corr = train[candidates + [TARGET]].corr(numeric_only=True)[TARGET].drop(TARGET)
    if args.corr_floor > 0:
        candidates = [c for c in candidates if abs(candidate_corr[c]) >= args.corr_floor]

    if args.min_size < 1 or args.max_size > len(candidates) or args.min_size > args.max_size:
        raise ValueError(f"Invalid size range {args.min_size}-{args.max_size} for {len(candidates)} candidates.")

    selection_idx, validation_idx, holdout_idx = make_splits(
        len(train),
        seed=args.seed,
        validation_frac=args.validation_frac,
        holdout_size=args.holdout_size,
    )

    X_all = train[candidates].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    y_all = pd.to_numeric(train[TARGET], errors="coerce").to_numpy(dtype=float)
    if np.isnan(X_all).any() or np.isnan(y_all).any():
        raise ValueError("Missing numeric values detected after feature preparation.")

    corr_matrix = np.corrcoef(X_all, rowvar=False)

    total_planned = sum(math.comb(len(candidates), k) for k in range(args.min_size, args.max_size + 1))
    print(f"Run timestamp: {run_ts}")
    print(f"Candidates ({len(candidates)}): {candidates}")
    print(f"Combination sizes: {args.min_size} through {args.max_size}")
    print(f"Planned combinations before skips: {total_planned:,}")
    print(f"Rows: selection={len(selection_idx)}, validation={len(validation_idx)}, holdout={len(holdout_idx)}")
    print(f"Selection metric: {args.metric}")

    rows = []
    skipped_rank = 0
    skipped_condition = 0
    skipped_pair_corr = 0
    evaluated = 0

    for size in range(args.min_size, args.max_size + 1):
        for combo in itertools.combinations(range(len(candidates)), size):
            combo = tuple(combo)

            pair_corr = np.abs(corr_matrix[np.ix_(combo, combo)])
            if size > 1 and np.nanmax(pair_corr[np.triu_indices(size, 1)]) > args.max_pair_corr:
                skipped_pair_corr += 1
                continue

            X_sel = X_all[np.ix_(selection_idx, combo)]
            X_design = np.column_stack([np.ones(len(X_sel)), X_sel])
            if np.linalg.matrix_rank(X_design) < X_design.shape[1]:
                skipped_rank += 1
                continue

            condition_number = standardization_condition_number(X_sel)
            if condition_number > args.max_condition:
                skipped_condition += 1
                continue

            y_sel = y_all[selection_idx]
            fit = fit_ols(X_sel, y_sel)
            val_r2, val_rmse = score_predictions(fit["coef"], X_all[np.ix_(validation_idx, combo)], y_all[validation_idx])
            holdout_r2, holdout_rmse = score_predictions(fit["coef"], X_all[np.ix_(holdout_idx, combo)], y_all[holdout_idx])
            terms = [candidates[i] for i in combo]
            evaluated += 1
            rows.append({
                "terms": ", ".join(terms),
                "term_count": size,
                "selection_r2": fit["r2"],
                "selection_adj_r2": fit["adj_r2"],
                "selection_rmse": fit["rmse"],
                "validation_r2": val_r2,
                "validation_rmse": val_rmse,
                "holdout_r2": holdout_r2,
                "holdout_rmse": holdout_rmse,
                "condition_number": condition_number,
                "max_abs_univariate_corr": max(abs(candidate_corr[t]) for t in terms),
                "min_abs_univariate_corr": min(abs(candidate_corr[t]) for t in terms),
            })

        print(f"Finished size {size}; evaluated so far: {evaluated:,}")

    if not rows:
        raise RuntimeError("No valid models were evaluated. Relax skip thresholds or check candidate pool.")

    results = pd.DataFrame(rows)
    sort_cols = [args.metric, "holdout_r2", "validation_r2", "selection_adj_r2"]
    sort_cols = list(dict.fromkeys(sort_cols))
    results = results.sort_values(sort_cols + ["term_count"], ascending=[False] * len(sort_cols) + [True]).reset_index(drop=True)

    top = results.head(args.top_n).copy()
    winner_terms = top.iloc[0]["terms"].split(", ")
    winner_combo = [candidates.index(t) for t in winner_terms]

    X_full = X_all[:, winner_combo]
    y_full = y_all
    full_fit = fit_ols(X_full, y_full)
    coef_table = coefficient_table(X_full, y_full, winner_terms, full_fit["coef"])
    reg_stats = regression_statistics(X_full, y_full, full_fit)
    equation = make_equation(winner_terms, full_fit["coef"])
    final_condition = standardization_condition_number(X_full)
    final_max_vif = max_vif(X_full)

    summary = {
        "run_timestamp": run_ts,
        "train_file": str(train_file),
        "rows": int(len(train)),
        "candidate_count": len(candidates),
        "candidates": candidates,
        "min_size": args.min_size,
        "max_size": args.max_size,
        "metric": args.metric,
        "seed": args.seed,
        "validation_rows": int(len(validation_idx)),
        "holdout_rows": int(len(holdout_idx)),
        "planned_combinations": int(total_planned),
        "evaluated_models": int(evaluated),
        "skipped_rank_deficient": int(skipped_rank),
        "skipped_high_condition": int(skipped_condition),
        "skipped_high_pair_corr": int(skipped_pair_corr),
        "winner_terms": winner_terms,
        "winner_search_metrics": top.iloc[0].to_dict(),
        "full_train_r2": full_fit["r2"],
        "full_train_adjusted_r2": full_fit["adj_r2"],
        "full_train_standard_error": full_fit["standard_error"],
        "full_train_condition_number": final_condition,
        "full_train_max_vif": final_max_vif,
        "equation": equation,
        "elapsed_seconds": round(time.time() - start, 3),
    }

    top_csv = out_dir / f"top_models_{run_ts}.csv"
    summary_json = out_dir / f"brute_force_summary_{run_ts}.json"
    equation_txt = out_dir / f"brute_force_equation_{run_ts}.txt"
    excel_xlsx = out_dir / f"brute_force_regression_outputs_{run_ts}.xlsx"
    all_csv = out_dir / f"all_evaluated_models_{run_ts}.csv"
    history_csv = out_dir / "brute_force_history.csv"

    top.to_csv(top_csv, index=False)
    if args.write_all_results:
        results.to_csv(all_csv, index=False)
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    equation_txt.write_text(equation + "\n", encoding="utf-8")

    with pd.ExcelWriter(excel_xlsx, engine="openpyxl") as writer:
        reg_stats.to_excel(writer, sheet_name="Regression Statistics", index=False)
        coef_table.to_excel(writer, sheet_name="Coefficients", index=False)
        top.to_excel(writer, sheet_name="Top Models", index=False)
        pd.DataFrame({
            "candidate": candidates,
            "classification": [classify_column(train, c) for c in candidates],
            "corr_with_target": [candidate_corr[c] for c in candidates],
        }).to_excel(writer, sheet_name="Candidate Pool", index=False)

    history_row = pd.DataFrame([{
        "run_timestamp": run_ts,
        "metric": args.metric,
        "term_count": len(winner_terms),
        "terms": ", ".join(winner_terms),
        "search_validation_r2": top.iloc[0]["validation_r2"],
        "search_holdout_r2": top.iloc[0]["holdout_r2"],
        "full_train_r2": full_fit["r2"],
        "full_train_adjusted_r2": full_fit["adj_r2"],
        "full_train_condition_number": final_condition,
        "full_train_max_vif": final_max_vif,
        "evaluated_models": evaluated,
        "elapsed_seconds": summary["elapsed_seconds"],
    }])
    if history_csv.exists():
        history = pd.read_csv(history_csv)
        history = pd.concat([history, history_row], ignore_index=True)
    else:
        history = history_row
    history.to_csv(history_csv, index=False)

    print("\nBest brute-force model")
    print("----------------------")
    print(f"Terms ({len(winner_terms)}): {winner_terms}")
    print(f"Search validation R2: {top.iloc[0]['validation_r2']:.6f}")
    print(f"Search holdout R2: {top.iloc[0]['holdout_r2']:.6f}")
    print(f"Full-train R2: {full_fit['r2']:.6f}")
    print(f"Full-train adjusted R2: {full_fit['adj_r2']:.6f}")
    print(f"Full-train condition number: {final_condition:.3f}")
    print(f"Full-train max VIF: {final_max_vif:.3f}")
    print(equation)
    print("\nSaved:")
    print(f"- {top_csv}")
    print(f"- {summary_json}")
    print(f"- {equation_txt}")
    print(f"- {excel_xlsx}")
    if args.write_all_results:
        print(f"- {all_csv}")
    print(f"- {history_csv}")


if __name__ == "__main__":
    main()
