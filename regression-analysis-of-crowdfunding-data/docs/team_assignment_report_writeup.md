# Predictive Model Selection Procedure

Our objective was to build an Excel-compatible linear regression model that predicts `CampaignPerformance` as accurately as possible while avoiding overfitting and perfect collinearity. We began by reviewing the assignment requirements and the Class 7 model-selection guidance, which emphasized adjusted R-squared, dummy-variable baselines, transformations for nonlinear relationships, and interaction terms. Because the final model needed to be usable in Excel, we restricted ourselves to variables that could be constructed directly from the training and test files using simple formulas.

We first converted the qualitative variables into indicator variables. For campaign category, we used `Health` and `Politics` indicators and omitted `Education` as the baseline group. For emotion, we used `Sadness`, `Anger`, and `Happiness` indicators and omitted `Hope` as the baseline group. This allowed us to compare each included category or emotion against a clear reference group while avoiding the dummy-variable trap. We also excluded `AmountRaised` from the model-selection process because it is not available in the test data and would create leakage.

Next, we conducted exploratory analysis of the numeric variables and the prebuilt engineered variables in the updated training file. Advertising spend and picture count were both heavily skewed, with many campaigns having low or zero values. To better capture diminishing returns and reduce the influence of extreme values, we used natural log transformations: `Log Ad Spend = ln(AdSpend + 1)` and `Log Picture Count = ln(PictureCount + 1)`. These transformations are simple to reproduce in Excel and are consistent with the Class 7 discussion of using logarithms when the marginal effect of a variable is likely to decline at higher levels.

We then used a systematic model-selection process. We began with a forward-selection framework, starting from a null model and adding variables that improved adjusted R-squared and predictive performance. We also compared the forward-selection results against backward elimination and broader candidate searches over plausible main effects, transformations, and interactions. Throughout this process, we prioritized adjusted R-squared but did not automatically choose the largest model. We checked internal validation performance, multicollinearity diagnostics, and whether each added variable produced a meaningful improvement. This helped us avoid specifications that looked slightly better in-sample but were unstable or difficult to justify.

The final selected model contains 10 predictors, which is well below the 16-variable maximum. The selected variables are:

| Predictor | Description |
|---|---|
| `Story` | Whether the campaign uses a story format |
| `Emotion_Sadness` | Sadness emotion indicator, relative to Hope |
| `Emotion_Anger` | Anger emotion indicator, relative to Hope |
| `Emotion_Happiness` | Happiness emotion indicator, relative to Hope |
| `Category_Health` | Health category indicator, relative to Education |
| `Category_Politics` | Politics category indicator, relative to Education |
| `Log Ad Spend` | `ln(AdSpend + 1)` |
| `Log Picture Count` | `ln(PictureCount + 1)` |
| `Story x Health` | Interaction between story format and Health category |
| `Story x Politics` | Interaction between story format and Politics category |

The final fitted model is:

```text
CampaignPerformance =
-0.0912
+ 0.1841*Story
- 0.1513*Emotion_Sadness
- 0.0392*Emotion_Anger
- 0.0193*Emotion_Happiness
+ 0.1033*Category_Health
+ 0.0379*Category_Politics
+ 0.0090*Log Ad Spend
+ 0.0153*Log Picture Count
- 0.0684*(Story x Health)
- 0.0821*(Story x Politics)
```

The model achieved an R-squared of `0.3751` and an adjusted R-squared of `0.3730` on the full training data, with a regression standard error of `0.1191`. The adjusted R-squared criterion is important because it rewards goodness-of-fit while penalizing unnecessary predictors. The final model also had low multicollinearity: all variance inflation factors were below approximately `2.1`, indicating that the selected predictors were not creating severe redundancy.

The coefficients are directionally consistent with the exploratory analysis. Story format is strongly associated with better campaign performance. Sadness, Anger, and Happiness all underperform relative to the Hope baseline, with Sadness having the largest negative association. Health and Politics campaigns outperform Education campaigns, holding other factors fixed. Log Ad Spend and Log Picture Count both have positive coefficients, suggesting that additional promotion and richer visual presentation are helpful, but with diminishing returns. Finally, the negative Story x Health and Story x Politics interaction terms indicate that although story format is generally beneficial, the incremental story benefit is smaller for Health and Politics campaigns than it is for the omitted Education baseline.

Overall, we selected this specification because it balances predictive strength, interpretability, and stability. It uses the main class concepts from multiple regression: dummy-variable baselines, log transformations, and interaction terms. It also remains practical for the assignment because every variable can be constructed in Excel and the final regression stays comfortably within the 16-variable limit.
