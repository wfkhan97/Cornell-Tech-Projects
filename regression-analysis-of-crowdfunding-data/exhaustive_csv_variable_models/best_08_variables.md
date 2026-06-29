# Best 8-Variable Regression Model

## Search Definition

- Source data: `CrowdfundingTrain.csv`
- Dependent variable: `CampaignPerformance`
- Candidate pool: every directly numeric CSV column except the dependent variable and the user-excluded `No.` and `AmountRaised` columns.
- Non-numeric raw labels (`Category`, `Emotion`) are not directly estimable in Excel's Regression tool; their CSV dummy columns were eligible.
- This follows the follow-up clarification to avoid using both `No.` and `AmountRaised`.
- Objective: highest in-sample R-squared. For a fixed number of predictors, this gives the same ranking as adjusted R-squared.
- Perfectly collinear combinations were considered and skipped when the design was not full rank.

## Exhaustive Search Audit

- Requested predictor count: 8
- Total combinations checked for this size: 203,490
- Full-rank combinations evaluated: 191,997
- Known dummy-trap combinations skipped before solving: 11,493
- Other singular combinations skipped: 0
- Search time: 2.38 seconds

## Selected Variables

1. `PictureCount`
2. `Ln_AdSpend`
3. `Story`
4. `Emotion_Sadness`
5. `Emotion_Anger`
6. `Emotion_Happiness`
7. `Category_Politics`
8. `Category_Health`

## Fit Summary

| Metric            | Value       |
| ----------------- | ----------- |
| Multiple R        | 0.604017    |
| R Square          | 0.364837    |
| Adjusted R Square | 0.363138    |
| Standard Error    | 0.120056    |
| Observations      | 3000.000000 |

## Equation

`CampaignPerformance = -0.0820265555 + 0.0074733725*PictureCount + 0.0088037346*Ln_AdSpend + 0.1459815924*Story - 0.1515904400*Emotion_Sadness - 0.0391307588*Emotion_Anger - 0.0205241191*Emotion_Happiness + 0.0207364297*Category_Politics + 0.0897911918*Category_Health`

## Coefficients

| Term              | Coefficient | Standard Error | t Stat     | P-value      | Lower 95% | Upper 95% |
| ----------------- | ----------- | -------------- | ---------- | ------------ | --------- | --------- |
| Intercept         | -0.082027   | 0.004863       | -16.868369 | 0.000000     | -0.091561 | -0.072492 |
| PictureCount      | 0.007473    | 0.002090       | 3.574979   | 0.000356     | 0.003374  | 0.011572  |
| Ln_AdSpend        | 0.008804    | 0.001591       | 5.533259   | 3.414853e-08 | 0.005684  | 0.011923  |
| Story             | 0.145982    | 0.005450       | 26.784770  | 0.000000     | 0.135295  | 0.156668  |
| Emotion_Sadness   | -0.151590   | 0.005894       | -25.718881 | 0.000000     | -0.163147 | -0.140033 |
| Emotion_Anger     | -0.039131   | 0.005954       | -6.571712  | 5.845857e-11 | -0.050806 | -0.027456 |
| Emotion_Happiness | -0.020524   | 0.006336       | -3.239274  | 0.001211     | -0.032948 | -0.008101 |
| Category_Politics | 0.020736    | 0.005241       | 3.956333   | 7.787703e-05 | 0.010459  | 0.031013  |
| Category_Health   | 0.089791    | 0.005579       | 16.093370  | 0.000000     | 0.078851  | 0.100731  |

## ANOVA

| Source     | df   | SS        | MS       | F          | Significance F |
| ---------- | ---- | --------- | -------- | ---------- | -------------- |
| Regression | 8    | 24.762833 | 3.095354 | 214.753553 | 0.000000       |
| Residual   | 2991 | 43.110832 | 0.014414 |            |                |
| Total      | 2999 | 67.873665 |          |            |                |

## VIF Diagnostics

| Term              | VIF      | Auxiliary R Square |
| ----------------- | -------- | ------------------ |
| Emotion_Sadness   | 1.171321 | 0.146263           |
| Emotion_Anger     | 1.170359 | 0.145561           |
| Emotion_Happiness | 1.154941 | 0.134155           |
| Category_Politics | 1.119936 | 0.107092           |
| Category_Health   | 1.117869 | 0.105440           |
| Ln_AdSpend        | 1.002064 | 0.002060           |
| Story             | 1.001514 | 0.001511           |
| PictureCount      | 1.001468 | 0.001466           |

## Eligible Numeric Predictors

`Duration`, `PriorCampaigns`, `PictureCount`, `WordCount`, `AdSpend`, `Ln_AdSpend`, `Featured`, `Story`, `Story_Sadness`, `Emotion_Sadness`, `Story_Anger`, `Emotion_Anger`, `Story_Happiness`, `Emotion_Happiness`, `Story_Hope`, `Emotion_Hope`, `Category_Politics`, `Category_Education`, `Category_Health`, `CampaignGoal`, `Ln_CampaignGoal`

## Excluded Direct Columns

`No.`, `Category`, `Emotion`, `AmountRaised`, `CampaignPerformance`
