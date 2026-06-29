# Best 13-Variable Regression Model

## Search Definition

- Source data: `CrowdfundingTrain.csv`
- Dependent variable: `CampaignPerformance`
- Candidate pool: every directly numeric CSV column except the dependent variable and the user-excluded `No.` and `AmountRaised` columns.
- Non-numeric raw labels (`Category`, `Emotion`) are not directly estimable in Excel's Regression tool; their CSV dummy columns were eligible.
- This follows the follow-up clarification to avoid using both `No.` and `AmountRaised`.
- Objective: highest in-sample R-squared. For a fixed number of predictors, this gives the same ranking as adjusted R-squared.
- Perfectly collinear combinations were considered and skipped when the design was not full rank.

## Exhaustive Search Audit

- Requested predictor count: 13
- Total combinations checked for this size: 203,490
- Full-rank combinations evaluated: 127,328
- Known dummy-trap combinations skipped before solving: 76,162
- Other singular combinations skipped: 0
- Search time: 1.95 seconds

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

## Fit Summary

| Metric            | Value       |
| ----------------- | ----------- |
| Multiple R        | 0.605523    |
| R Square          | 0.366658    |
| Adjusted R Square | 0.363901    |
| Standard Error    | 0.119984    |
| Observations      | 3000.000000 |

## Equation

`CampaignPerformance = -0.2564114048 + 0.0001366397*Duration + 0.0026964240*PriorCampaigns + 0.0075297915*PictureCount + 0.0000252482*WordCount - 0.0006004103*AdSpend + 0.0392476957*Ln_AdSpend - 0.0809129357*Featured + 0.1424882770*Story + 0.1124539125*Emotion_Anger + 0.1310583856*Emotion_Happiness + 0.1517517032*Emotion_Hope + 0.0203320370*Category_Politics + 0.0894101580*Category_Health`

## Coefficients

| Term              | Coefficient  | Standard Error | t Stat     | P-value  | Lower 95%     | Upper 95%    |
| ----------------- | ------------ | -------------- | ---------- | -------- | ------------- | ------------ |
| Intercept         | -0.256411    | 0.011403       | -22.485666 | 0.000000 | -0.278771     | -0.234052    |
| Duration          | 0.000137     | 7.889831e-05   | 1.731846   | 0.083404 | -1.806083e-05 | 0.000291     |
| PriorCampaigns    | 0.002696     | 0.001639       | 1.644944   | 0.100087 | -0.000518     | 0.005911     |
| PictureCount      | 0.007530     | 0.002090       | 3.602264   | 0.000321 | 0.003431      | 0.011628     |
| WordCount         | 2.524816e-05 | 2.091451e-05   | 1.207208   | 0.227448 | -1.576015e-05 | 6.625647e-05 |
| AdSpend           | -0.000600    | 0.000541       | -1.109426  | 0.267336 | -0.001662     | 0.000461     |
| Ln_AdSpend        | 0.039248     | 0.026073       | 1.505316   | 0.132349 | -0.011875     | 0.090370     |
| Featured          | -0.080913    | 0.072698       | -1.113007  | 0.265795 | -0.223455     | 0.061629     |
| Story             | 0.142488     | 0.005812       | 24.515267  | 0.000000 | 0.131092      | 0.153885     |
| Emotion_Anger     | 0.112454     | 0.006927       | 16.234647  | 0.000000 | 0.098872      | 0.126036     |
| Emotion_Happiness | 0.131058     | 0.007262       | 18.046207  | 0.000000 | 0.116819      | 0.145298     |
| Emotion_Hope      | 0.151752     | 0.005893       | 25.751655  | 0.000000 | 0.140197      | 0.163306     |
| Category_Politics | 0.020332     | 0.005246       | 3.875616   | 0.000109 | 0.010046      | 0.030618     |
| Category_Health   | 0.089410     | 0.005581       | 16.021202  | 0.000000 | 0.078468      | 0.100353     |

## ANOVA

| Source     | df   | SS        | MS       | F          | Significance F |
| ---------- | ---- | --------- | -------- | ---------- | -------------- |
| Regression | 13   | 24.886413 | 1.914339 | 132.974714 | 0.000000       |
| Residual   | 2986 | 42.987252 | 0.014396 |            |                |
| Total      | 2999 | 67.873665 |          |            |                |

## VIF Diagnostics

| Term              | VIF        | Auxiliary R Square |
| ----------------- | ---------- | ------------------ |
| Ln_AdSpend        | 269.411872 | 0.996288           |
| Featured          | 128.069472 | 0.992192           |
| AdSpend           | 37.276857  | 0.973174           |
| Emotion_Hope      | 1.776961   | 0.437242           |
| Emotion_Anger     | 1.585708   | 0.369367           |
| Emotion_Happiness | 1.519161   | 0.341742           |
| PriorCampaigns    | 1.141511   | 0.123968           |
| Story             | 1.140359   | 0.123083           |
| Category_Politics | 1.123340   | 0.109798           |
| Category_Health   | 1.119750   | 0.106943           |
| Duration          | 1.057682   | 0.054536           |
| WordCount         | 1.003617   | 0.003604           |
| PictureCount      | 1.002503   | 0.002497           |

## Eligible Numeric Predictors

`Duration`, `PriorCampaigns`, `PictureCount`, `WordCount`, `AdSpend`, `Ln_AdSpend`, `Featured`, `Story`, `Story_Sadness`, `Emotion_Sadness`, `Story_Anger`, `Emotion_Anger`, `Story_Happiness`, `Emotion_Happiness`, `Story_Hope`, `Emotion_Hope`, `Category_Politics`, `Category_Education`, `Category_Health`, `CampaignGoal`, `Ln_CampaignGoal`

## Excluded Direct Columns

`No.`, `Category`, `Emotion`, `AmountRaised`, `CampaignPerformance`
