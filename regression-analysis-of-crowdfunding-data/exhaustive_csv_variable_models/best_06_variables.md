# Best 6-Variable Regression Model

## Search Definition

- Source data: `CrowdfundingTrain.csv`
- Dependent variable: `CampaignPerformance`
- Candidate pool: every directly numeric CSV column except the dependent variable and the user-excluded `No.` and `AmountRaised` columns.
- Non-numeric raw labels (`Category`, `Emotion`) are not directly estimable in Excel's Regression tool; their CSV dummy columns were eligible.
- This follows the follow-up clarification to avoid using both `No.` and `AmountRaised`.
- Objective: highest in-sample R-squared. For a fixed number of predictors, this gives the same ranking as adjusted R-squared.
- Perfectly collinear combinations were considered and skipped when the design was not full rank.

## Exhaustive Search Audit

- Requested predictor count: 6
- Total combinations checked for this size: 54,264
- Full-rank combinations evaluated: 53,296
- Known dummy-trap combinations skipped before solving: 968
- Other singular combinations skipped: 0
- Search time: 0.66 seconds

## Selected Variables

1. `Ln_AdSpend`
2. `Story`
3. `Emotion_Sadness`
4. `Emotion_Hope`
5. `Category_Politics`
6. `Category_Health`

## Fit Summary

| Metric            | Value       |
| ----------------- | ----------- |
| Multiple R        | 0.600671    |
| R Square          | 0.360806    |
| Adjusted R Square | 0.359525    |
| Standard Error    | 0.120396    |
| Observations      | 3000.000000 |

## Equation

`CampaignPerformance = -0.1041606714 + 0.0087478240*Ln_AdSpend + 0.1454776648*Story - 0.1206099296*Emotion_Sadness + 0.0309786517*Emotion_Hope + 0.0215066046*Category_Politics + 0.0903564580*Category_Health`

## Coefficients

| Term              | Coefficient | Standard Error | t Stat     | P-value      | Lower 95% | Upper 95% |
| ----------------- | ----------- | -------------- | ---------- | ------------ | --------- | --------- |
| Intercept         | -0.104161   | 0.004462       | -23.343603 | 0.000000     | -0.112910 | -0.095412 |
| Ln_AdSpend        | 0.008748    | 0.001596       | 5.482766   | 4.535598e-08 | 0.005619  | 0.011876  |
| Story             | 0.145478    | 0.005464       | 26.624498  | 0.000000     | 0.134764  | 0.156191  |
| Emotion_Sadness   | -0.120610   | 0.006091       | -19.801475 | 0.000000     | -0.132553 | -0.108667 |
| Emotion_Hope      | 0.030979    | 0.004948       | 6.261077   | 4.370135e-10 | 0.021277  | 0.040680  |
| Category_Politics | 0.021507    | 0.005253       | 4.094058   | 4.351046e-05 | 0.011206  | 0.031807  |
| Category_Health   | 0.090356    | 0.005594       | 16.153808  | 0.000000     | 0.079389  | 0.101324  |

## ANOVA

| Source     | df   | SS        | MS       | F          | Significance F |
| ---------- | ---- | --------- | -------- | ---------- | -------------- |
| Regression | 6    | 24.489223 | 4.081537 | 281.576526 | 0.000000       |
| Residual   | 2993 | 43.384442 | 0.014495 |            |                |
| Total      | 2999 | 67.873665 |          |            |                |

## VIF Diagnostics

| Term              | VIF      | Auxiliary R Square |
| ----------------- | -------- | ------------------ |
| Emotion_Hope      | 1.244144 | 0.196234           |
| Emotion_Sadness   | 1.243799 | 0.196012           |
| Category_Politics | 1.118637 | 0.106055           |
| Category_Health   | 1.117194 | 0.104900           |
| Ln_AdSpend        | 1.001998 | 0.001994           |
| Story             | 1.000942 | 0.000941           |

## Eligible Numeric Predictors

`Duration`, `PriorCampaigns`, `PictureCount`, `WordCount`, `AdSpend`, `Ln_AdSpend`, `Featured`, `Story`, `Story_Sadness`, `Emotion_Sadness`, `Story_Anger`, `Emotion_Anger`, `Story_Happiness`, `Emotion_Happiness`, `Story_Hope`, `Emotion_Hope`, `Category_Politics`, `Category_Education`, `Category_Health`, `CampaignGoal`, `Ln_CampaignGoal`

## Excluded Direct Columns

`No.`, `Category`, `Emotion`, `AmountRaised`, `CampaignPerformance`
