# Team Assignment 2 Report Draft

## Approach

I used the training data to build an Excel-compatible multiple linear regression for `CampaignPerformance`, excluding `AmountRaised` because it is unavailable in the test file. Following the Class 7 guidance, I treated this as a model-selection horse race: I created omitted-baseline dummies for category and emotion, tested log transformations for skewed numeric variables, and evaluated sensible interaction terms involving story format and campaign category. The omitted baselines are Education for category and Hope for emotion, so the final model avoids dummy traps.

Model selection used adjusted R-squared as the primary in-sample criterion, then checked validation behavior and VIF diagnostics to avoid unstable specifications. Although some larger models produced slightly higher in-sample fit, our group chose the 10-variable specification because it offered a better balance of predictive strength, interpretability, and protection against overfitting.

## Final Selected Model

The selected 10-predictor model has R-squared `0.3751`, adjusted R-squared `0.3730`, and regression standard error `0.1191` on the full training data. The model also maintained low multicollinearity, with all VIF values below approximately `2.1`.

Constructed variables:

- `Log Ad Spend = LN(AdSpend + 1)`
- `Log Picture Count = LN(PictureCount + 1)`
- `Category_Health` and `Category_Politics`, with Education omitted
- `Emotion_Anger`, `Emotion_Happiness`, and `Emotion_Sadness`, with Hope omitted
- `Story x Health = Story * Category_Health`
- `Story x Politics = Story * Category_Politics`

Selected terms:

- `Story`
- `Emotion_Sadness`
- `Emotion_Anger`
- `Emotion_Happiness`
- `Category_Health`
- `Category_Politics`
- `Log Ad Spend`
- `Log Picture Count`
- `Story x Health`
- `Story x Politics`

Final equation:

`CampaignPerformance = -0.0912 + 0.1841*Story - 0.1513*Emotion_Sadness - 0.0392*Emotion_Anger - 0.0193*Emotion_Happiness + 0.1033*Category_Health + 0.0379*Category_Politics + 0.0090*Log Ad Spend + 0.0153*Log Picture Count - 0.0684*(Story x Health) - 0.0821*(Story x Politics)`

## Model Comparison

We did evaluate larger models, including 16-variable candidates with slightly higher adjusted R-squared, but our group did not want to chase a small in-sample gain at the cost of extra complexity and higher overfitting risk. The 10-variable model stayed comfortably under the assignment limit, used only interpretable Excel-friendly terms, and still delivered strong fit statistics.

## Conclusion

Our final conclusion was to submit the 10-variable model rather than a larger specification. Even though some expanded models fit the training data slightly better, the 10-variable version gave us the cleaner balance of predictive strength, stability, and explainability that we wanted as a group. It captures the main patterns in the data through story effects, emotion controls, category controls, two log transformations, and two interpretable interaction terms, while helping reduce the risk of overfitting.
