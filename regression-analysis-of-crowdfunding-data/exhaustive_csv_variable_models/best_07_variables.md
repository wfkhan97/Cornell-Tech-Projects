# Best 7-Variable Regression Model

## Search Definition

- Source data: `CrowdfundingTrain.csv`
- Dependent variable: `CampaignPerformance`
- Candidate pool: every directly numeric CSV column except the dependent variable and the user-excluded `No.` and `AmountRaised` columns.
- Non-numeric raw labels (`Category`, `Emotion`) are not directly estimable in Excel's Regression tool; their CSV dummy columns were eligible.
- This follows the follow-up clarification to avoid using both `No.` and `AmountRaised`.
- Objective: highest in-sample R-squared. For a fixed number of predictors, this gives the same ranking as adjusted R-squared.
- Perfectly collinear combinations were considered and skipped when the design was not full rank.

## Exhaustive Search Audit

- Requested predictor count: 7
- Total combinations checked for this size: 116,280
- Full-rank combinations evaluated: 112,421
- Known dummy-trap combinations skipped before solving: 3,859
- Other singular combinations skipped: 0
- Search time: 1.44 seconds

## Selected Variables

1. `PictureCount`
2. `Ln_AdSpend`
3. `Story`
4. `Emotion_Sadness`
5. `Emotion_Hope`
6. `Category_Politics`
7. `Category_Education`

## Fit Summary

| Metric            | Value       |
| ----------------- | ----------- |
| Multiple R        | 0.602876    |
| R Square          | 0.363460    |
| Adjusted R Square | 0.361971    |
| Standard Error    | 0.120166    |
| Observations      | 3000.000000 |

## Equation

`CampaignPerformance = -0.0225737244 + 0.0073892401*PictureCount + 0.0087819192*Ln_AdSpend + 0.1456859340*Story - 0.1209333371*Emotion_Sadness + 0.0306448119*Emotion_Hope - 0.0690251158*Category_Politics - 0.0900756885*Category_Education`

## Coefficients

| Term               | Coefficient | Standard Error | t Stat     | P-value      | Lower 95% | Upper 95% |
| ------------------ | ----------- | -------------- | ---------- | ------------ | --------- | --------- |
| Intercept          | -0.022574   | 0.006139       | -3.677304  | 0.000240     | -0.034610 | -0.010537 |
| PictureCount       | 0.007389    | 0.002092       | 3.531938   | 0.000419     | 0.003287  | 0.011491  |
| Ln_AdSpend         | 0.008782    | 0.001592       | 5.514575   | 3.794038e-08 | 0.005659  | 0.011904  |
| Story              | 0.145686    | 0.005454       | 26.712114  | 0.000000     | 0.134992  | 0.156380  |
| Emotion_Sadness    | -0.120933   | 0.006080       | -19.890338 | 0.000000     | -0.132855 | -0.109012 |
| Emotion_Hope       | 0.030645    | 0.004939       | 6.204330   | 6.249896e-10 | 0.020960  | 0.040330  |
| Category_Politics  | -0.069025   | 0.006308       | -10.943122 | 0.000000     | -0.081393 | -0.056657 |
| Category_Education | -0.090076   | 0.005583       | -16.132816 | 0.000000     | -0.101023 | -0.079128 |

## ANOVA

| Source     | df   | SS        | MS       | F          | Significance F |
| ---------- | ---- | --------- | -------- | ---------- | -------------- |
| Regression | 7    | 24.669355 | 3.524194 | 244.058686 | 0.000000       |
| Residual   | 2992 | 43.204310 | 0.014440 |            |                |
| Total      | 2999 | 67.873665 |          |            |                |

## VIF Diagnostics

| Term               | VIF      | Auxiliary R Square |
| ------------------ | -------- | ------------------ |
| Category_Politics  | 1.619001 | 0.382335           |
| Category_Education | 1.618379 | 0.382098           |
| Emotion_Hope       | 1.244600 | 0.196529           |
| Emotion_Sadness    | 1.244081 | 0.196194           |
| Ln_AdSpend         | 1.002035 | 0.002031           |
| PictureCount       | 1.001218 | 0.001216           |
| Story              | 1.001059 | 0.001058           |

## Eligible Numeric Predictors

`Duration`, `PriorCampaigns`, `PictureCount`, `WordCount`, `AdSpend`, `Ln_AdSpend`, `Featured`, `Story`, `Story_Sadness`, `Emotion_Sadness`, `Story_Anger`, `Emotion_Anger`, `Story_Happiness`, `Emotion_Happiness`, `Story_Hope`, `Emotion_Hope`, `Category_Politics`, `Category_Education`, `Category_Health`, `CampaignGoal`, `Ln_CampaignGoal`

## Excluded Direct Columns

`No.`, `Category`, `Emotion`, `AmountRaised`, `CampaignPerformance`
