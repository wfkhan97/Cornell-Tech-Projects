# Best 9-Variable Regression Model

## Search Definition

- Source data: `CrowdfundingTrain.csv`
- Dependent variable: `CampaignPerformance`
- Candidate pool: every directly numeric CSV column except the dependent variable and the user-excluded `No.` and `AmountRaised` columns.
- Non-numeric raw labels (`Category`, `Emotion`) are not directly estimable in Excel's Regression tool; their CSV dummy columns were eligible.
- This follows the follow-up clarification to avoid using both `No.` and `AmountRaised`.
- Objective: highest in-sample R-squared. For a fixed number of predictors, this gives the same ranking as adjusted R-squared.
- Perfectly collinear combinations were considered and skipped when the design was not full rank.

## Exhaustive Search Audit

- Requested predictor count: 9
- Total combinations checked for this size: 293,930
- Full-rank combinations evaluated: 267,463
- Known dummy-trap combinations skipped before solving: 26,467
- Other singular combinations skipped: 0
- Search time: 3.91 seconds

## Selected Variables

1. `Duration`
2. `PictureCount`
3. `Ln_AdSpend`
4. `Story`
5. `Emotion_Sadness`
6. `Emotion_Anger`
7. `Emotion_Happiness`
8. `Category_Politics`
9. `Category_Health`

## Fit Summary

| Metric            | Value       |
| ----------------- | ----------- |
| Multiple R        | 0.604587    |
| R Square          | 0.365525    |
| Adjusted R Square | 0.363616    |
| Standard Error    | 0.120011    |
| Observations      | 3000.000000 |

## Equation

`CampaignPerformance = -0.0904094120 + 0.0001418014*Duration + 0.0074708332*PictureCount + 0.0094499523*Ln_AdSpend + 0.1459202544*Story - 0.1517859931*Emotion_Sadness - 0.0391859975*Emotion_Anger - 0.0204105850*Emotion_Happiness + 0.0203547686*Category_Politics + 0.0894732742*Category_Health`

## Coefficients

| Term              | Coefficient | Standard Error | t Stat     | P-value      | Lower 95%     | Upper 95% |
| ----------------- | ----------- | -------------- | ---------- | ------------ | ------------- | --------- |
| Intercept         | -0.090409   | 0.006730       | -13.433544 | 0.000000     | -0.103606     | -0.077213 |
| Duration          | 0.000142    | 7.873682e-05   | 1.800954   | 0.071811     | -1.258245e-05 | 0.000296  |
| PictureCount      | 0.007471    | 0.002090       | 3.575103   | 0.000356     | 0.003373      | 0.011568  |
| Ln_AdSpend        | 0.009450    | 0.001630       | 5.795969   | 7.500975e-09 | 0.006253      | 0.012647  |
| Story             | 0.145920    | 0.005448       | 26.783031  | 0.000000     | 0.135238      | 0.156603  |
| Emotion_Sadness   | -0.151786   | 0.005893       | -25.757341 | 0.000000     | -0.163341     | -0.140231 |
| Emotion_Anger     | -0.039186   | 0.005952       | -6.583369  | 5.411538e-11 | -0.050857     | -0.027515 |
| Emotion_Happiness | -0.020411   | 0.006334       | -3.222403  | 0.001285     | -0.032830     | -0.007991 |
| Category_Politics | 0.020355    | 0.005244       | 3.881797   | 0.000106     | 0.010073      | 0.030636  |
| Category_Health   | 0.089473    | 0.005580       | 16.034373  | 0.000000     | 0.078532      | 0.100414  |

## ANOVA

| Source     | df   | SS        | MS       | F          | Significance F |
| ---------- | ---- | --------- | -------- | ---------- | -------------- |
| Regression | 9    | 24.809547 | 2.756616 | 191.395609 | 0.000000       |
| Residual   | 2990 | 43.064117 | 0.014403 |            |                |
| Total      | 2999 | 67.873665 |          |            |                |

## VIF Diagnostics

| Term              | VIF      | Auxiliary R Square |
| ----------------- | -------- | ------------------ |
| Emotion_Sadness   | 1.171719 | 0.146553           |
| Emotion_Anger     | 1.170390 | 0.145584           |
| Emotion_Happiness | 1.155055 | 0.134241           |
| Category_Politics | 1.121768 | 0.108550           |
| Category_Health   | 1.118988 | 0.106336           |
| Ln_AdSpend        | 1.053068 | 0.050393           |
| Duration          | 1.052885 | 0.050229           |
| Story             | 1.001553 | 0.001550           |
| PictureCount      | 1.001468 | 0.001466           |

## Eligible Numeric Predictors

`Duration`, `PriorCampaigns`, `PictureCount`, `WordCount`, `AdSpend`, `Ln_AdSpend`, `Featured`, `Story`, `Story_Sadness`, `Emotion_Sadness`, `Story_Anger`, `Emotion_Anger`, `Story_Happiness`, `Emotion_Happiness`, `Story_Hope`, `Emotion_Hope`, `Category_Politics`, `Category_Education`, `Category_Health`, `CampaignGoal`, `Ln_CampaignGoal`

## Excluded Direct Columns

`No.`, `Category`, `Emotion`, `AmountRaised`, `CampaignPerformance`
