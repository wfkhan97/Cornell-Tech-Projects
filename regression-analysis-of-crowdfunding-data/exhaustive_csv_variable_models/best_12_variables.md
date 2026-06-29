# Best 12-Variable Regression Model

## Search Definition

- Source data: `CrowdfundingTrain.csv`
- Dependent variable: `CampaignPerformance`
- Candidate pool: every directly numeric CSV column except the dependent variable and the user-excluded `No.` and `AmountRaised` columns.
- Non-numeric raw labels (`Category`, `Emotion`) are not directly estimable in Excel's Regression tool; their CSV dummy columns were eligible.
- This follows the follow-up clarification to avoid using both `No.` and `AmountRaised`.
- Objective: highest in-sample R-squared. For a fixed number of predictors, this gives the same ranking as adjusted R-squared.
- Perfectly collinear combinations were considered and skipped when the design was not full rank.

## Exhaustive Search Audit

- Requested predictor count: 12
- Total combinations checked for this size: 293,930
- Full-rank combinations evaluated: 212,496
- Known dummy-trap combinations skipped before solving: 81,434
- Other singular combinations skipped: 0
- Search time: 2.97 seconds

## Selected Variables

1. `Duration`
2. `PriorCampaigns`
3. `PictureCount`
4. `WordCount`
5. `Ln_AdSpend`
6. `Story`
7. `Emotion_Anger`
8. `Emotion_Happiness`
9. `Emotion_Hope`
10. `Category_Politics`
11. `Category_Health`
12. `Ln_CampaignGoal`

## Fit Summary

| Metric            | Value       |
| ----------------- | ----------- |
| Multiple R        | 0.605346    |
| R Square          | 0.366444    |
| Adjusted R Square | 0.363899    |
| Standard Error    | 0.119985    |
| Observations      | 3000.000000 |

## Equation

`CampaignPerformance = -0.2400192313 + 0.0001383680*Duration + 0.0026235621*PriorCampaigns + 0.0074444610*PictureCount + 0.0000244980*WordCount + 0.0094349842*Ln_AdSpend + 0.1427172450*Story + 0.1124127451*Emotion_Anger + 0.1311322204*Emotion_Happiness + 0.1518870700*Emotion_Hope + 0.0202372583*Category_Politics + 0.0894473723*Category_Health - 0.0020611540*Ln_CampaignGoal`

## Coefficients

| Term              | Coefficient  | Standard Error | t Stat    | P-value      | Lower 95%     | Upper 95%    |
| ----------------- | ------------ | -------------- | --------- | ------------ | ------------- | ------------ |
| Intercept         | -0.240019    | 0.031337       | -7.659358 | 2.509104e-14 | -0.301463     | -0.178575    |
| Duration          | 0.000138     | 7.874736e-05   | 1.757113  | 0.079001     | -1.603653e-05 | 0.000293     |
| PriorCampaigns    | 0.002624     | 0.001638       | 1.601446  | 0.109384     | -0.000589     | 0.005836     |
| PictureCount      | 0.007444     | 0.002090       | 3.562614  | 0.000373     | 0.003347      | 0.011542     |
| WordCount         | 2.449801e-05 | 2.090269e-05   | 1.172002  | 0.241290     | -1.648712e-05 | 6.548314e-05 |
| Ln_AdSpend        | 0.009435     | 0.001631       | 5.785223  | 7.991738e-09 | 0.006237      | 0.012633     |
| Story             | 0.142717     | 0.005809       | 24.569941 | 0.000000     | 0.131328      | 0.154107     |
| Emotion_Anger     | 0.112413     | 0.006926       | 16.230711 | 0.000000     | 0.098833      | 0.125993     |
| Emotion_Happiness | 0.131132     | 0.007260       | 18.061210 | 0.000000     | 0.116896      | 0.145368     |
| Emotion_Hope      | 0.151887     | 0.005893       | 25.775364 | 0.000000     | 0.140333      | 0.163441     |
| Category_Politics | 0.020237     | 0.005243       | 3.859860  | 0.000116     | 0.009957      | 0.030518     |
| Category_Health   | 0.089447     | 0.005580       | 16.031398 | 0.000000     | 0.078507      | 0.100387     |
| Ln_CampaignGoal   | -0.002061    | 0.003703       | -0.556577 | 0.577858     | -0.009322     | 0.005200     |

## ANOVA

| Source     | df   | SS        | MS       | F          | Significance F |
| ---------- | ---- | --------- | -------- | ---------- | -------------- |
| Regression | 12   | 24.871883 | 2.072657 | 143.971391 | 0.000000       |
| Residual   | 2987 | 43.001781 | 0.014396 |            |                |
| Total      | 2999 | 67.873665 |          |            |                |

## VIF Diagnostics

| Term              | VIF      | Auxiliary R Square |
| ----------------- | -------- | ------------------ |
| Emotion_Hope      | 1.776854 | 0.437208           |
| Emotion_Anger     | 1.585310 | 0.369209           |
| Emotion_Happiness | 1.518343 | 0.341387           |
| PriorCampaigns    | 1.140152 | 0.122924           |
| Story             | 1.138938 | 0.121989           |
| Category_Politics | 1.121992 | 0.108728           |
| Category_Health   | 1.119253 | 0.106547           |
| Ln_AdSpend        | 1.054107 | 0.051329           |
| Duration          | 1.053636 | 0.050905           |
| Ln_CampaignGoal   | 1.003080 | 0.003071           |
| WordCount         | 1.002480 | 0.002473           |
| PictureCount      | 1.001840 | 0.001837           |

## Eligible Numeric Predictors

`Duration`, `PriorCampaigns`, `PictureCount`, `WordCount`, `AdSpend`, `Ln_AdSpend`, `Featured`, `Story`, `Story_Sadness`, `Emotion_Sadness`, `Story_Anger`, `Emotion_Anger`, `Story_Happiness`, `Emotion_Happiness`, `Story_Hope`, `Emotion_Hope`, `Category_Politics`, `Category_Education`, `Category_Health`, `CampaignGoal`, `Ln_CampaignGoal`

## Excluded Direct Columns

`No.`, `Category`, `Emotion`, `AmountRaised`, `CampaignPerformance`
