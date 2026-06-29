# Best 5-Variable Regression Model

## Search Definition

- Source data: `CrowdfundingTrain.csv`
- Dependent variable: `CampaignPerformance`
- Candidate pool: every directly numeric CSV column except the dependent variable and the user-excluded `No.` and `AmountRaised` columns.
- Non-numeric raw labels (`Category`, `Emotion`) are not directly estimable in Excel's Regression tool; their CSV dummy columns were eligible.
- This follows the follow-up clarification to avoid using both `No.` and `AmountRaised`.
- Objective: highest in-sample R-squared. For a fixed number of predictors, this gives the same ranking as adjusted R-squared.
- Perfectly collinear combinations were considered and skipped when the design was not full rank.

## Exhaustive Search Audit

- Requested predictor count: 5
- Total combinations checked for this size: 20,349
- Full-rank combinations evaluated: 20,178
- Known dummy-trap combinations skipped before solving: 171
- Other singular combinations skipped: 0
- Search time: 0.23 seconds

## Selected Variables

1. `Ln_AdSpend`
2. `Story`
3. `Emotion_Sadness`
4. `Emotion_Hope`
5. `Category_Health`

## Fit Summary

| Metric            | Value       |
| ----------------- | ----------- |
| Multiple R        | 0.597684    |
| R Square          | 0.357226    |
| Adjusted R Square | 0.356153    |
| Standard Error    | 0.120713    |
| Observations      | 3000.000000 |

## Equation

`CampaignPerformance = -0.0971492972 + 0.0089895120*Ln_AdSpend + 0.1460098353*Story - 0.1206969742*Emotion_Sadness + 0.0313363629*Emotion_Hope + 0.0829734303*Category_Health`

## Coefficients

| Term            | Coefficient | Standard Error | t Stat     | P-value      | Lower 95% | Upper 95% |
| --------------- | ----------- | -------------- | ---------- | ------------ | --------- | --------- |
| Intercept       | -0.097149   | 0.004131       | -23.516223 | 0.000000     | -0.105249 | -0.089049 |
| Ln_AdSpend      | 0.008990    | 0.001599       | 5.623325   | 2.045681e-08 | 0.005855  | 0.012124  |
| Story           | 0.146010    | 0.005477       | 26.659378  | 0.000000     | 0.135271  | 0.156749  |
| Emotion_Sadness | -0.120697   | 0.006107       | -19.763933 | 0.000000     | -0.132671 | -0.108723 |
| Emotion_Hope    | 0.031336    | 0.004960       | 6.317754   | 3.047875e-10 | 0.021611  | 0.041062  |
| Category_Health | 0.082973    | 0.005309       | 15.629556  | 0.000000     | 0.072564  | 0.093383  |

## ANOVA

| Source     | df   | SS        | MS       | F          | Significance F |
| ---------- | ---- | --------- | -------- | ---------- | -------------- |
| Regression | 5    | 24.246262 | 4.849252 | 332.787675 | 0.000000       |
| Residual   | 2994 | 43.627402 | 0.014572 |            |                |
| Total      | 2999 | 67.873665 |          |            |                |

## VIF Diagnostics

| Term            | VIF      | Auxiliary R Square |
| --------------- | -------- | ------------------ |
| Emotion_Sadness | 1.243784 | 0.196002           |
| Emotion_Hope    | 1.243756 | 0.195984           |
| Category_Health | 1.001070 | 0.001069           |
| Ln_AdSpend      | 1.000626 | 0.000626           |
| Story           | 1.000376 | 0.000376           |

## Eligible Numeric Predictors

`Duration`, `PriorCampaigns`, `PictureCount`, `WordCount`, `AdSpend`, `Ln_AdSpend`, `Featured`, `Story`, `Story_Sadness`, `Emotion_Sadness`, `Story_Anger`, `Emotion_Anger`, `Story_Happiness`, `Emotion_Happiness`, `Story_Hope`, `Emotion_Hope`, `Category_Politics`, `Category_Education`, `Category_Health`, `CampaignGoal`, `Ln_CampaignGoal`

## Excluded Direct Columns

`No.`, `Category`, `Emotion`, `AmountRaised`, `CampaignPerformance`
