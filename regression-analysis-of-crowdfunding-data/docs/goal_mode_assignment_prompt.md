# Goal Mode Prompt: Team Assignment 2 Regression Search

Your goal is to complete `Team Assignment 2.pdf` using `CrowdfundingTrain.csv`, while using the modeling guidance from `Class 7 - Slides.pdf` and any other sound predictive modeling methods that still produce an Excel-compatible linear regression.

Work in `/Users/WK/Documents/team_assign_2_data_analytics`.

Relevant files:

- Assignment: `/Users/WK/Documents/team_assign_2_data_analytics/Team Assignment 2.pdf`
- Training data: `/Users/WK/Documents/team_assign_2_data_analytics/CrowdfundingTrain.csv`
- Test data: `/Users/WK/Documents/team_assign_2_data_analytics/CrowdfundingTest.csv`
- Class slides: `/Users/WK/Documents/Cornell/NCCY 5010 Data Analytics and Modeling with AI/Class 7 - Slides.pdf`

Objective:

Find the best possible Excel-compatible linear regression model for predicting `CampaignPerformance`, with a maximum of 16 predictors, maximizing adjusted R-squared while avoiding overfitting, perfect collinearity, leakage, and unstable specifications.

Important constraints:

- The final model must be a linear regression that can be estimated in Excel's Regression tool after constructing any necessary variables.
- Do not use `AmountRaised` as a predictor because it is unavailable in the test data.
- Use no more than 16 predictors in the final regression.
- Avoid dummy traps and perfect collinearity. For each categorical variable, choose a baseline and omit it.
- Do not chase tiny adjusted R-squared gains if they require unstable, redundant, or hard-to-justify variables.
- Prefer a model that is strong, stable, and explainable over one that is only microscopically better in-sample.

Use the Class 7 concepts explicitly:

- Multiple regression with controls.
- Dummy variables with omitted baselines.
- Nonlinear transformations, including logs for diminishing returns and possible squared terms where sensible.
- Interaction terms, especially where theory or the data suggests combined effects.
- Forward selection using adjusted R-squared.
- Backward elimination using adjusted R-squared.
- Treat model selection as a horse race: compare multiple reasonable algorithms and specifications.

Suggested workflow:

1. Read the assignment PDF and Class 7 slides first.
2. Inspect the actual columns in `CrowdfundingTrain.csv`; do not assume old column names or old engineered variables.
3. Build or verify Excel-compatible features:
   - category dummies,
   - emotion dummies,
   - log transforms such as `Ln_AdSpend` and `Ln_CampaignGoal`,
   - sensible squared terms,
   - sensible interactions such as Story x category and Story x emotion.
4. Define a candidate pool that excludes leakage and avoids perfect collinearity.
5. Run multiple model-selection approaches:
   - forward selection by adjusted R-squared,
   - backward elimination by adjusted R-squared,
   - brute-force or targeted combination search over plausible candidate pools,
   - validation or repeated holdout checks to detect overfitting.
6. For any serious candidate model, compute:
   - adjusted R-squared,
   - R-squared,
   - RMSE on validation/internal holdout,
   - coefficient table,
   - VIF or similar multicollinearity diagnostics,
   - warnings for unstable terms.
7. Choose a final model with at most 16 predictors. The final selection should have the highest credible adjusted R-squared without obvious overfitting or instability.
8. Refit the final model on the full training data.
9. Produce the Excel-style regression output:
   - Regression Statistics,
   - ANOVA,
   - coefficients,
   - standard errors,
   - t stats,
   - p-values,
   - 95% confidence intervals.
10. Apply the final model to `CrowdfundingTest.csv` and replace the `CampaignPerformance` question marks with predictions.
11. Save all final outputs in a clearly named folder, including:
   - final model equation,
   - final regression table,
   - final prediction file,
   - model comparison log,
   - short report draft explaining the procedure and selected model.

Deliverables:

- A final model specification with no more than 16 variables.
- The final regression equation.
- Excel-style final regression output.
- Test-set prediction file with all `CampaignPerformance` values filled in.
- A concise report draft, no more than two pages, explaining the systematic model-selection procedure and why the final model was chosen.
- A brief note comparing forward selection, backward elimination, and any brute-force or validation-based search results.

Be persistent in Goal mode. Continue trying reasonable transformations, interactions, and model-selection strategies until the final answer is genuinely competitive and well documented. Keep logs of what you tried so the final choice is defensible.
