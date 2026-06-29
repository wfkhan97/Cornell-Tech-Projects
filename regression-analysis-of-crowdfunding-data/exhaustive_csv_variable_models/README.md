# Exhaustive CSV Variable Regression Search

This folder contains the best ordinary least-squares model for each requested predictor count from 5 through 15.

## Eligibility Rule

The search used every directly numeric column in `CrowdfundingTrain.csv` except `CampaignPerformance`, `No.`, and `AmountRaised` as an eligible predictor. The raw text columns `Category` and `Emotion` are not directly estimable in Excel's Regression tool, but the CSV already contains their dummy variables and those dummies were included in the exhaustive search.

## How To Read The Files

- `best_models_summary.csv`: one-row summary for each model size.
- `best_05_variables.md` through `best_15_variables.md`: dedicated explanation files with search audit, selected terms, equation, regression output, ANOVA, and VIF diagnostics.
- `best_XX_coefficients.csv`, `best_XX_regression_statistics.csv`, `best_XX_anova.csv`, and `best_XX_vif.csv`: machine-readable tables for each size.
- `search_audit.json`: full eligibility and search metadata.

## Important Caveat

`No.` and `AmountRaised` were excluded per the follow-up instruction. Among the remaining directly numeric CSV predictors, the search is exhaustive for each requested model size.
