# Prompt For New Agent: Brute-Force Regression Search

You are being asked to compare a brute-force regression search against an existing stepwise/validation workflow. Use the Python file `scripts/brute_force_regression_search.py` exclusively for the brute-force search logic. Do not replace it with forward selection, backward elimination, LASSO, random forest, or any non-linear model. The assignment constraint is that the final model must be an Excel-compatible linear regression.

## Context

The working folder contains:

- `CrowdfundingTrain.csv`
- `CrowdfundingTest.csv`
- `scripts/brute_force_regression_search.py`
- the assignment PDF and other supporting workflow files

The updated training file already includes engineered variables such as log transforms, dummy variables, and Story x Emotion interaction-style variables. The brute-force script inspects and uses the actual columns in the current training file. It excludes `AmountRaised` because that variable is unavailable in the test data and would leak information.

## Your Task

Run a brute-force search over regression models using combinations that start at 5 variables and go through 12 variables. The goal is to see whether exhaustive combination search can beat or challenge the existing selected model.

Use this command from the project folder:

```bash
python3 scripts/brute_force_regression_search.py --min-size 5 --max-size 12 --top-n 500 --write-all-results
```

If the bundled runtime is needed, use:

```bash
/Users/WK/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 scripts/brute_force_regression_search.py --min-size 5 --max-size 12 --top-n 500 --write-all-results
```

The script will:

- construct Excel-compatible engineered columns when needed,
- build a safe candidate pool from the updated training CSV,
- avoid dummy traps by excluding baseline dummy columns,
- evaluate every valid 5- through 12-variable combination,
- skip rank-deficient or extremely unstable designs,
- score models using validation R-squared by default,
- report internal holdout metrics,
- refit the winning model on the full training data,
- save top model rankings, the final equation, regression outputs, and run history.

## What To Report Back

After the run finishes, summarize:

1. The exact command you ran.
2. How many model combinations were planned, evaluated, and skipped.
3. The winning model terms.
4. The winning model equation.
5. Validation R-squared and RMSE.
6. Internal holdout R-squared and RMSE.
7. Full-train R-squared and adjusted R-squared.
8. Any instability warnings, especially high condition number or high VIF.
9. Whether the brute-force winner materially improves on the existing 10-term stepwise/intersection model.
10. Whether the gain is worth the added complexity or instability.

## Suggested Robustness Checks

If time allows, run the same brute-force search with a few different seeds:

```bash
python3 scripts/brute_force_regression_search.py --min-size 5 --max-size 12 --top-n 500 --seed 101 --write-all-results
python3 scripts/brute_force_regression_search.py --min-size 5 --max-size 12 --top-n 500 --seed 202 --write-all-results
python3 scripts/brute_force_regression_search.py --min-size 5 --max-size 12 --top-n 500 --seed 303 --write-all-results
```

Compare whether the same terms keep appearing. If a model wins only under one split but looks unstable or much worse under other seeds, say so clearly.

## Existing Baseline To Compare Against

The previous warning-free selected model used these 10 terms:

```text
Story
Emotion_Sadness
Category_Education
Category_Politics
Ln_AdSpend
Emotion_Anger
Emotion_Happiness
PictureCount
PriorCampaigns
Ln_CampaignGoal
```

Its latest recorded metrics were approximately:

- validation R-squared: `0.4153`
- validation RMSE: `0.1084`
- internal holdout R-squared: `0.3630`
- internal holdout RMSE: `0.1173`
- full-train R-squared: `0.3655`
- full-train adjusted R-squared: `0.3634`

Do not assume the brute-force result is better just because it has more variables. Prefer a smaller or more stable model when the improvement is tiny.
