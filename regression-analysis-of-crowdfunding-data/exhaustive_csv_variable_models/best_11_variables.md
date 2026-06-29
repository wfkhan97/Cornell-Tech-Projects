# Best 11-Variable Regression Model

## Search Definition

- Source data: `CrowdfundingTrain.csv`
- Dependent variable: `CampaignPerformance`
- Candidate pool: every directly numeric CSV column except the dependent variable and the user-excluded `No.` and `AmountRaised` columns.
- Non-numeric raw labels (`Category`, `Emotion`) are not directly estimable in Excel's Regression tool; their CSV dummy columns were eligible.
- This follows the follow-up clarification to avoid using both `No.` and `AmountRaised`.
- Objective: highest in-sample R-squared. For a fixed number of predictors, this gives the same ranking as adjusted R-squared.
- Perfectly collinear combinations were considered and skipped when the design was not full rank.

## Exhaustive Search Audit

- Requested predictor count: 11
- Total combinations checked for this size: 352,716
- Full-rank combinations evaluated: 282,855
- Known dummy-trap combinations skipped before solving: 69,861
- Other singular combinations skipped: 0
- Search time: 3.94 seconds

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

## Fit Summary

| Metric            | Value       |
| ----------------- | ----------- |
| Multiple R        | 0.605292    |
| R Square          | 0.366378    |
| Adjusted R Square | 0.364045    |
| Standard Error    | 0.119971    |
| Observations      | 3000.000000 |

## Equation

`CampaignPerformance = -0.2562669779 + 0.0001380779*Duration + 0.0026573501*PriorCampaigns + 0.0074668012*PictureCount + 0.0000247056*WordCount + 0.0094484811*Ln_AdSpend + 0.1427243548*Story + 0.1123809537*Emotion_Anger + 0.1311211482*Emotion_Happiness + 0.1518474487*Emotion_Hope + 0.0202712463*Category_Politics + 0.0894905427*Category_Health`

## Coefficients

| Term              | Coefficient  | Standard Error | t Stat     | P-value      | Lower 95%     | Upper 95%    |
| ----------------- | ------------ | -------------- | ---------- | ------------ | ------------- | ------------ |
| Intercept         | -0.256267    | 0.011392       | -22.495800 | 0.000000     | -0.278603     | -0.233930    |
| Duration          | 0.000138     | 7.873654e-05   | 1.753670   | 0.079590     | -1.630545e-05 | 0.000292     |
| PriorCampaigns    | 0.002657     | 0.001637       | 1.623372   | 0.104615     | -0.000552     | 0.005867     |
| PictureCount      | 0.007467     | 0.002089       | 3.574378   | 0.000357     | 0.003371      | 0.011563     |
| WordCount         | 2.470557e-05 | 2.089695e-05   | 1.182257   | 0.237198     | -1.626830e-05 | 6.567944e-05 |
| Ln_AdSpend        | 0.009448     | 0.001631       | 5.794809   | 7.552957e-09 | 0.006251      | 0.012646     |
| Story             | 0.142724     | 0.005808       | 24.574062  | 0.000000     | 0.131336      | 0.154112     |
| Emotion_Anger     | 0.112381     | 0.006925       | 16.228547  | 0.000000     | 0.098803      | 0.125959     |
| Emotion_Happiness | 0.131121     | 0.007260       | 18.061839  | 0.000000     | 0.116887      | 0.145355     |
| Emotion_Hope      | 0.151847     | 0.005892       | 25.773498  | 0.000000     | 0.140295      | 0.163399     |
| Category_Politics | 0.020271     | 0.005242       | 3.867052   | 0.000113     | 0.009993      | 0.030550     |
| Category_Health   | 0.089491     | 0.005578       | 16.042538  | 0.000000     | 0.078553      | 0.100428     |

## ANOVA

| Source     | df   | SS        | MS       | F          | Significance F |
| ---------- | ---- | --------- | -------- | ---------- | -------------- |
| Regression | 11   | 24.867424 | 2.260675 | 157.067820 | 0.000000       |
| Residual   | 2988 | 43.006241 | 0.014393 |            |                |
| Total      | 2999 | 67.873665 |          |            |                |

## VIF Diagnostics

| Term              | VIF      | Auxiliary R Square |
| ----------------- | -------- | ------------------ |
| Emotion_Hope      | 1.776595 | 0.437125           |
| Emotion_Anger     | 1.585203 | 0.369166           |
| Emotion_Happiness | 1.518332 | 0.341382           |
| Story             | 1.138932 | 0.121985           |
| PriorCampaigns    | 1.138587 | 0.121718           |
| Category_Politics | 1.121840 | 0.108607           |
| Category_Health   | 1.119037 | 0.106375           |
| Ln_AdSpend        | 1.053873 | 0.051119           |
| Duration          | 1.053589 | 0.050864           |
| WordCount         | 1.002160 | 0.002156           |
| PictureCount      | 1.001470 | 0.001468           |

## Eligible Numeric Predictors

`Duration`, `PriorCampaigns`, `PictureCount`, `WordCount`, `AdSpend`, `Ln_AdSpend`, `Featured`, `Story`, `Story_Sadness`, `Emotion_Sadness`, `Story_Anger`, `Emotion_Anger`, `Story_Happiness`, `Emotion_Happiness`, `Story_Hope`, `Emotion_Hope`, `Category_Politics`, `Category_Education`, `Category_Health`, `CampaignGoal`, `Ln_CampaignGoal`

## Excluded Direct Columns

`No.`, `Category`, `Emotion`, `AmountRaised`, `CampaignPerformance`
