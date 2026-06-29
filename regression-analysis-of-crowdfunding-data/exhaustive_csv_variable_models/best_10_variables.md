# Best 10-Variable Regression Model

## Search Definition

- Source data: `CrowdfundingTrain.csv`
- Dependent variable: `CampaignPerformance`
- Candidate pool: every directly numeric CSV column except the dependent variable and the user-excluded `No.` and `AmountRaised` columns.
- Non-numeric raw labels (`Category`, `Emotion`) are not directly estimable in Excel's Regression tool; their CSV dummy columns were eligible.
- This follows the follow-up clarification to avoid using both `No.` and `AmountRaised`.
- Objective: highest in-sample R-squared. For a fixed number of predictors, this gives the same ranking as adjusted R-squared.
- Perfectly collinear combinations were considered and skipped when the design was not full rank.

## Exhaustive Search Audit

- Requested predictor count: 10
- Total combinations checked for this size: 352,716
- Full-rank combinations evaluated: 304,602
- Known dummy-trap combinations skipped before solving: 48,114
- Other singular combinations skipped: 0
- Search time: 4.16 seconds

## Selected Variables

1. `Duration`
2. `PriorCampaigns`
3. `PictureCount`
4. `Ln_AdSpend`
5. `Story`
6. `Emotion_Sadness`
7. `Emotion_Anger`
8. `Emotion_Hope`
9. `Category_Education`
10. `Category_Health`

## Fit Summary

| Metric            | Value       |
| ----------------- | ----------- |
| Multiple R        | 0.605047    |
| R Square          | 0.366082    |
| Adjusted R Square | 0.363961    |
| Standard Error    | 0.119979    |
| Observations      | 3000.000000 |

## Equation

`CampaignPerformance = -0.0953860652 + 0.0001401686*Duration + 0.0026513178*PriorCampaigns + 0.0074662023*PictureCount + 0.0094920414*Ln_AdSpend + 0.1426545259*Story - 0.1311960005*Emotion_Sadness - 0.0185619945*Emotion_Anger + 0.0207104597*Emotion_Hope - 0.0203047644*Category_Education + 0.0691455973*Category_Health`

## Coefficients

| Term               | Coefficient | Standard Error | t Stat     | P-value      | Lower 95%     | Upper 95% |
| ------------------ | ----------- | -------------- | ---------- | ------------ | ------------- | --------- |
| Intercept          | -0.095386   | 0.009096       | -10.486547 | 0.000000     | -0.113221     | -0.077551 |
| Duration           | 0.000140    | 7.872192e-05   | 1.780553   | 0.075087     | -1.418607e-05 | 0.000295  |
| PriorCampaigns     | 0.002651    | 0.001637       | 1.619587   | 0.105426     | -0.000559     | 0.005861  |
| PictureCount       | 0.007466    | 0.002089       | 3.573853   | 0.000357     | 0.003370      | 0.011562  |
| Ln_AdSpend         | 0.009492    | 0.001630       | 5.822624   | 6.408672e-09 | 0.006296      | 0.012688  |
| Story              | 0.142655    | 0.005808       | 24.561676  | 0.000000     | 0.131266      | 0.154043  |
| Emotion_Sadness    | -0.131196   | 0.007260       | -18.071634 | 0.000000     | -0.145431     | -0.116961 |
| Emotion_Anger      | -0.018562   | 0.007303       | -2.541565  | 0.011086     | -0.032882     | -0.004242 |
| Emotion_Hope       | 0.020710    | 0.006335       | 3.269237   | 0.001091     | 0.008289      | 0.033132  |
| Category_Education | -0.020305   | 0.005242       | -3.873245  | 0.000110     | -0.030584     | -0.010026 |
| Category_Health    | 0.069146    | 0.006298       | 10.979129  | 0.000000     | 0.056797      | 0.081494  |

## ANOVA

| Source     | df   | SS        | MS       | F          | Significance F |
| ---------- | ---- | --------- | -------- | ---------- | -------------- |
| Regression | 10   | 24.847306 | 2.484731 | 172.611861 | 0.000000       |
| Residual   | 2989 | 43.026359 | 0.014395 |            |                |
| Total      | 2999 | 67.873665 |          |            |                |

## VIF Diagnostics

| Term               | VIF      | Auxiliary R Square |
| ------------------ | -------- | ------------------ |
| Emotion_Hope       | 2.053757 | 0.513087           |
| Emotion_Sadness    | 1.779279 | 0.437975           |
| Emotion_Anger      | 1.762981 | 0.432779           |
| Category_Education | 1.431161 | 0.301266           |
| Category_Health    | 1.426172 | 0.298822           |
| Story              | 1.138814 | 0.121894           |
| PriorCampaigns     | 1.138576 | 0.121710           |
| Ln_AdSpend         | 1.053335 | 0.050635           |
| Duration           | 1.053058 | 0.050385           |
| PictureCount       | 1.001470 | 0.001468           |

## Eligible Numeric Predictors

`Duration`, `PriorCampaigns`, `PictureCount`, `WordCount`, `AdSpend`, `Ln_AdSpend`, `Featured`, `Story`, `Story_Sadness`, `Emotion_Sadness`, `Story_Anger`, `Emotion_Anger`, `Story_Happiness`, `Emotion_Happiness`, `Story_Hope`, `Emotion_Hope`, `Category_Politics`, `Category_Education`, `Category_Health`, `CampaignGoal`, `Ln_CampaignGoal`

## Excluded Direct Columns

`No.`, `Category`, `Emotion`, `AmountRaised`, `CampaignPerformance`
