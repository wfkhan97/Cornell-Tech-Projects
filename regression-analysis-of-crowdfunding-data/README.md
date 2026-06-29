# Team Assignment 2 Data Analytics

This repo contains our full workflow for the crowdfunding regression assignment: the source data, the notebooks and scripts we used to explore models, the brute-force and stepwise experiment logs, and the final submission-ready outputs.

## Final Group Conclusion

Our group chose the 10-variable model because it gave us a cleaner balance of fit, interpretability, and lower overfitting risk than the larger alternatives we tested.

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

Key statistics:

- R-squared `0.3751`
- Adjusted R-squared `0.3730`
- Regression standard error `0.1191`
- Max VIF about `2.1`

Final equation:

`CampaignPerformance = -0.0912 + 0.1841*Story - 0.1513*Emotion_Sadness - 0.0392*Emotion_Anger - 0.0193*Emotion_Happiness + 0.1033*Category_Health + 0.0379*Category_Politics + 0.0090*Log Ad Spend + 0.0153*Log Picture Count - 0.0684*(Story x Health) - 0.0821*(Story x Politics)`

## Start Here

If someone opens this repo for the first time, these are the best entry points:

- [docs/team_assignment_report_writeup.md](/Users/WK/Documents/team_assign_2_data_analytics/docs/team_assignment_report_writeup.md): the clearest short explanation of the final model choice
- [deliverables/final_report_draft.md](/Users/WK/Documents/team_assign_2_data_analytics/deliverables/final_report_draft.md): longer report draft aligned to the final 10-variable conclusion
- [deliverables/final_regression_output.xlsx](/Users/WK/Documents/team_assign_2_data_analytics/deliverables/final_regression_output.xlsx): final regression tables
- [deliverables/CrowdfundingTest_predictions.xlsx](/Users/WK/Documents/team_assign_2_data_analytics/deliverables/CrowdfundingTest_predictions.xlsx): prediction file for the test set
- [deliverables/model_comparison_log.csv](/Users/WK/Documents/team_assign_2_data_analytics/deliverables/model_comparison_log.csv): comparison of the major candidate models

## Repo Structure

- [CrowdfundingTrain.csv](/Users/WK/Documents/team_assign_2_data_analytics/CrowdfundingTrain.csv) and [CrowdfundingTest.csv](/Users/WK/Documents/team_assign_2_data_analytics/CrowdfundingTest.csv): source data used throughout the project
- [Team Assignment 2.pdf](/Users/WK/Documents/team_assign_2_data_analytics/Team%20Assignment%202.pdf): assignment prompt
- [docs/](/Users/WK/Documents/team_assign_2_data_analytics/docs): prompts, writeups, and human-readable project notes
- [scripts/](/Users/WK/Documents/team_assign_2_data_analytics/scripts): reproducible code for search, workbook building, and notebook generation
- [deliverables/](/Users/WK/Documents/team_assign_2_data_analytics/deliverables): final submission artifacts and polished output tables
- [model_runs/](/Users/WK/Documents/team_assign_2_data_analytics/model_runs): experiment history from broader workflow runs
- [exhaustive_csv_variable_models/](/Users/WK/Documents/team_assign_2_data_analytics/exhaustive_csv_variable_models): exhaustive best-subset results by predictor count
- [crowdfunding_regression_workflow.ipynb](/Users/WK/Documents/team_assign_2_data_analytics/crowdfunding_regression_workflow.ipynb) and [crowdfunding_updated_selection_workflow.ipynb](/Users/WK/Documents/team_assign_2_data_analytics/crowdfunding_updated_selection_workflow.ipynb): notebook-based exploration paths kept at the repo root for easy opening

## What We Tried

The repo shows more than just one final model:

- forward-selection style search for stable Excel-compatible models
- backward elimination as a stress test
- local refinements to stronger candidates
- brute-force searches to check whether exhaustive combinations could materially beat the simpler models

The important takeaway is that larger models did not automatically win. We used adjusted R-squared, validation behavior, and multicollinearity checks together, then chose the 10-variable model because the extra complexity in larger versions was not worth it.

## Reproducible Pieces

If someone wants to retrace the workflow:

- [scripts/brute_force_regression_search.py](/Users/WK/Documents/team_assign_2_data_analytics/scripts/brute_force_regression_search.py): brute-force Excel-compatible subset search
- [scripts/exhaustive_csv_variable_search.py](/Users/WK/Documents/team_assign_2_data_analytics/scripts/exhaustive_csv_variable_search.py): best-subset search over numeric CSV columns
- [scripts/complete_team_assignment_2.py](/Users/WK/Documents/team_assign_2_data_analytics/scripts/complete_team_assignment_2.py): reproducible modeling and deliverable-building workflow
- [scripts/build_final_workbooks.mjs](/Users/WK/Documents/team_assign_2_data_analytics/scripts/build_final_workbooks.mjs): workbook formatting/export helper
- [docs/goal_mode_assignment_prompt.md](/Users/WK/Documents/team_assign_2_data_analytics/docs/goal_mode_assignment_prompt.md): ready-to-paste Goal mode prompt for rerunning the assignment workflow
- [docs/brute_force_agent_prompt.md](/Users/WK/Documents/team_assign_2_data_analytics/docs/brute_force_agent_prompt.md): prompt used for the brute-force comparison pass

## Notes For A Public Push

- The repo is organized so a reader can understand the final answer first, then inspect the experiment trail.
- The final selected model is described in `docs/` and backed by the tables and predictions in `deliverables/`.
- The larger search artifacts are still included because they explain how we ruled out more complex alternatives.
