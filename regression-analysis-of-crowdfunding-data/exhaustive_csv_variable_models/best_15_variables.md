# Best 15-Variable Regression Model

## Search Definition

- Source data: `CrowdfundingTrain.csv`
- Dependent variable: `CampaignPerformance`
- Candidate pool: every directly numeric CSV column except the dependent variable and the user-excluded `No.` and `AmountRaised` columns.
- Non-numeric raw labels (`Category`, `Emotion`) are not directly estimable in Excel's Regression tool; their CSV dummy columns were eligible.
- This follows the follow-up clarification to avoid using both `No.` and `AmountRaised`.
- Objective: highest in-sample R-squared. For a fixed number of predictors, this gives the same ranking as adjusted R-squared.
- Perfectly collinear combinations were considered and skipped when the design was not full rank.

## Exhaustive Search Audit

- Requested predictor count: 15
- Total combinations checked for this size: 54,264
- Full-rank combinations evaluated: 20,875
- Known dummy-trap combinations skipped before solving: 33,389
- Other singular combinations skipped: 0
- Search time: 0.34 seconds

## Selected Variables

1. `Duration`
2. `PriorCampaigns`
3. `PictureCount`
4. `WordCount`
5. `AdSpend`
6. `Ln_AdSpend`
7. `Featured`
8. `Story`
9. `Emotion_Anger`
10. `Emotion_Happiness`
11. `Emotion_Hope`
12. `Category_Politics`
13. `Category_Health`
14. `CampaignGoal`
15. `Ln_CampaignGoal`

## Fit Summary

| Metric            | Value       |
| ----------------- | ----------- |
| Multiple R        | 0.605617    |
| R Square          | 0.366772    |
| Adjusted R Square | 0.363589    |
| Standard Error    | 0.120014    |
| Observations      | 3000.000000 |

## Equation

`CampaignPerformance = -0.2095791068 + 0.0001353916*Duration + 0.0026590133*PriorCampaigns + 0.0075155177*PictureCount + 0.0000247674*WordCount - 0.0006072658*AdSpend + 0.0395973077*Ln_AdSpend - 0.0819494805*Featured + 0.1425353926*Story + 0.1124801026*Emotion_Anger + 0.1310799475*Emotion_Happiness + 0.1516882725*Emotion_Hope + 0.0202510622*Category_Politics + 0.0893600495*Category_Health + 0.0000013238*CampaignGoal - 0.0064523107*Ln_CampaignGoal`

## Coefficients

| Term              | Coefficient  | Standard Error | t Stat    | P-value  | Lower 95%     | Upper 95%    |
| ----------------- | ------------ | -------------- | --------- | -------- | ------------- | ------------ |
| Intercept         | -0.209579    | 0.070261       | -2.982857 | 0.002879 | -0.347344     | -0.071814    |
| Duration          | 0.000135     | 7.898429e-05   | 1.714159  | 0.086603 | -1.947753e-05 | 0.000290     |
| PriorCampaigns    | 0.002659     | 0.001641       | 1.620606  | 0.105208 | -0.000558     | 0.005876     |
| PictureCount      | 0.007516     | 0.002091       | 3.593790  | 0.000331 | 0.003415      | 0.011616     |
| WordCount         | 2.476738e-05 | 2.093042e-05   | 1.183320  | 0.236777 | -1.627214e-05 | 6.580691e-05 |
| AdSpend           | -0.000607    | 0.000542       | -1.121196 | 0.262295 | -0.001669     | 0.000455     |
| Ln_AdSpend        | 0.039597     | 0.026101       | 1.517059  | 0.129358 | -0.011581     | 0.090776     |
| Featured          | -0.081949    | 0.072786       | -1.125902 | 0.260298 | -0.224665     | 0.060766     |
| Story             | 0.142535     | 0.005815       | 24.513106 | 0.000000 | 0.131134      | 0.153937     |
| Emotion_Anger     | 0.112480     | 0.006929       | 16.233926 | 0.000000 | 0.098895      | 0.126066     |
| Emotion_Happiness | 0.131080     | 0.007264       | 18.044613 | 0.000000 | 0.116837      | 0.145323     |
| Emotion_Hope      | 0.151688     | 0.005898       | 25.716550 | 0.000000 | 0.140123      | 0.163254     |
| Category_Politics | 0.020251     | 0.005249       | 3.858306  | 0.000117 | 0.009960      | 0.030542     |
| Category_Health   | 0.089360     | 0.005583       | 16.006756 | 0.000000 | 0.078414      | 0.100306     |
| CampaignGoal      | 1.323836e-06 | 2.693782e-06   | 0.491441  | 0.623151 | -3.958022e-06 | 6.605693e-06 |
| Ln_CampaignGoal   | -0.006452    | 0.009748       | -0.661908 | 0.508081 | -0.025566     | 0.012661     |

## ANOVA

| Source     | df   | SS        | MS       | F          | Significance F |
| ---------- | ---- | --------- | -------- | ---------- | -------------- |
| Regression | 15   | 24.894179 | 1.659612 | 115.224317 | 0.000000       |
| Residual   | 2984 | 42.979486 | 0.014403 |            |                |
| Total      | 2999 | 67.873665 |          |            |                |

## VIF Diagnostics

| Term              | VIF        | Auxiliary R Square |
| ----------------- | ---------- | ------------------ |
| Ln_AdSpend        | 269.871968 | 0.996295           |
| Featured          | 128.317192 | 0.992207           |
| AdSpend           | 37.318302  | 0.973203           |
| CampaignGoal      | 6.955287   | 0.856224           |
| Ln_CampaignGoal   | 6.946875   | 0.856050           |
| Emotion_Hope      | 1.779456   | 0.438030           |
| Emotion_Anger     | 1.585811   | 0.369408           |
| Emotion_Happiness | 1.519186   | 0.341753           |
| PriorCampaigns    | 1.143087   | 0.125176           |
| Story             | 1.140756   | 0.123388           |
| Category_Politics | 1.123882   | 0.110227           |
| Category_Health   | 1.119967   | 0.107116           |
| Duration          | 1.059470   | 0.056132           |
| WordCount         | 1.004653   | 0.004631           |
| PictureCount      | 1.002930   | 0.002922           |

## Eligible Numeric Predictors

`Duration`, `PriorCampaigns`, `PictureCount`, `WordCount`, `AdSpend`, `Ln_AdSpend`, `Featured`, `Story`, `Story_Sadness`, `Emotion_Sadness`, `Story_Anger`, `Emotion_Anger`, `Story_Happiness`, `Emotion_Happiness`, `Story_Hope`, `Emotion_Hope`, `Category_Politics`, `Category_Education`, `Category_Health`, `CampaignGoal`, `Ln_CampaignGoal`

## Excluded Direct Columns

`No.`, `Category`, `Emotion`, `AmountRaised`, `CampaignPerformance`
