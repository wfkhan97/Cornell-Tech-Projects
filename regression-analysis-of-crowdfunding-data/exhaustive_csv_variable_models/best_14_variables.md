# Best 14-Variable Regression Model

## Search Definition

- Source data: `CrowdfundingTrain.csv`
- Dependent variable: `CampaignPerformance`
- Candidate pool: every directly numeric CSV column except the dependent variable and the user-excluded `No.` and `AmountRaised` columns.
- Non-numeric raw labels (`Category`, `Emotion`) are not directly estimable in Excel's Regression tool; their CSV dummy columns were eligible.
- This follows the follow-up clarification to avoid using both `No.` and `AmountRaised`.
- Objective: highest in-sample R-squared. For a fixed number of predictors, this gives the same ranking as adjusted R-squared.
- Perfectly collinear combinations were considered and skipped when the design was not full rank.

## Exhaustive Search Audit

- Requested predictor count: 14
- Total combinations checked for this size: 116,280
- Full-rank combinations evaluated: 59,472
- Known dummy-trap combinations skipped before solving: 56,808
- Other singular combinations skipped: 0
- Search time: 0.91 seconds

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
14. `Ln_CampaignGoal`

## Fit Summary

| Metric            | Value       |
| ----------------- | ----------- |
| Multiple R        | 0.605575    |
| R Square          | 0.366721    |
| Adjusted R Square | 0.363751    |
| Standard Error    | 0.119999    |
| Observations      | 3000.000000 |

## Equation

`CampaignPerformance = -0.2404812850 + 0.0001369598*Duration + 0.0026635792*PriorCampaigns + 0.0075078371*PictureCount + 0.0000250382*WordCount - 0.0005985543*AdSpend + 0.0390876629*Ln_AdSpend - 0.0804373435*Featured + 0.1424823463*Story + 0.1124841070*Emotion_Anger + 0.1310705112*Emotion_Happiness + 0.1517908982*Emotion_Hope + 0.0202995634*Category_Politics + 0.0893689375*Category_Health - 0.0020211408*Ln_CampaignGoal`

## Coefficients

| Term              | Coefficient  | Standard Error | t Stat    | P-value      | Lower 95%     | Upper 95%    |
| ----------------- | ------------ | -------------- | --------- | ------------ | ------------- | ------------ |
| Intercept         | -0.240481    | 0.031343       | -7.672501 | 2.264855e-14 | -0.301938     | -0.179025    |
| Duration          | 0.000137     | 7.890977e-05   | 1.735651  | 0.082729     | -1.776321e-05 | 0.000292     |
| PriorCampaigns    | 0.002664     | 0.001641       | 1.623622  | 0.104562     | -0.000553     | 0.005880     |
| PictureCount      | 0.007508     | 0.002091       | 3.590673  | 0.000335     | 0.003408      | 0.011608     |
| WordCount         | 2.503824e-05 | 2.092051e-05   | 1.196828  | 0.231469     | -1.598183e-05 | 6.605832e-05 |
| AdSpend           | -0.000599    | 0.000541       | -1.105845 | 0.268883     | -0.001660     | 0.000463     |
| Ln_AdSpend        | 0.039088     | 0.026077       | 1.498907  | 0.134004     | -0.012044     | 0.090219     |
| Featured          | -0.080437    | 0.072711       | -1.106256 | 0.268705     | -0.223007     | 0.062132     |
| Story             | 0.142482     | 0.005813       | 24.511321 | 0.000000     | 0.131085      | 0.153880     |
| Emotion_Anger     | 0.112484     | 0.006928       | 16.236578 | 0.000000     | 0.098900      | 0.126068     |
| Emotion_Happiness | 0.131071     | 0.007263       | 18.045670 | 0.000000     | 0.116829      | 0.145312     |
| Emotion_Hope      | 0.151791     | 0.005894       | 25.753364 | 0.000000     | 0.140234      | 0.163348     |
| Category_Politics | 0.020300     | 0.005247       | 3.868722  | 0.000112     | 0.010011      | 0.030588     |
| Category_Health   | 0.089369     | 0.005582       | 16.010466 | 0.000000     | 0.078424      | 0.100314     |
| Ln_CampaignGoal   | -0.002021    | 0.003704       | -0.545650 | 0.585347     | -0.009284     | 0.005242     |

## ANOVA

| Source     | df   | SS        | MS       | F          | Significance F |
| ---------- | ---- | --------- | -------- | ---------- | -------------- |
| Regression | 14   | 24.890700 | 1.777907 | 123.468747 | 0.000000       |
| Residual   | 2985 | 42.982965 | 0.014400 |            |                |
| Total      | 2999 | 67.873665 |          |            |                |

## VIF Diagnostics

| Term              | VIF        | Auxiliary R Square |
| ----------------- | ---------- | ------------------ |
| Ln_AdSpend        | 269.445955 | 0.996289           |
| Featured          | 128.087877 | 0.992193           |
| AdSpend           | 37.278329  | 0.973175           |
| Emotion_Hope      | 1.777225   | 0.437325           |
| Emotion_Anger     | 1.585809   | 0.369407           |
| Emotion_Happiness | 1.519175   | 0.341748           |
| PriorCampaigns    | 1.143050   | 0.125148           |
| Story             | 1.140363   | 0.123086           |
| Category_Politics | 1.123485   | 0.109912           |
| Category_Health   | 1.119955   | 0.107107           |
| Duration          | 1.057741   | 0.054589           |
| WordCount         | 1.003956   | 0.003941           |
| Ln_CampaignGoal   | 1.003297   | 0.003287           |
| PictureCount      | 1.002874   | 0.002866           |

## Eligible Numeric Predictors

`Duration`, `PriorCampaigns`, `PictureCount`, `WordCount`, `AdSpend`, `Ln_AdSpend`, `Featured`, `Story`, `Story_Sadness`, `Emotion_Sadness`, `Story_Anger`, `Emotion_Anger`, `Story_Happiness`, `Emotion_Happiness`, `Story_Hope`, `Emotion_Hope`, `Category_Politics`, `Category_Education`, `Category_Health`, `CampaignGoal`, `Ln_CampaignGoal`

## Excluded Direct Columns

`No.`, `Category`, `Emotion`, `AmountRaised`, `CampaignPerformance`
