# Gradient Boosting Experiment Report

## Scope

This is an alternative model experiment for next-month category-level report counts only. It does not predict recalls, confirm product defects, or measure product safety.

## Data and evaluation protocol

- Input: `data/processed/category_month_features.csv`.
- Exact existing chronological split reused: train 2012-03–2022-04 (1,830 rows); validation 2022-05–2024-06 (390 rows); test 2024-07–2026-09 (405 rows).
- Missing-history rows were excluded by the existing split helper, with no imputation. All categories share each time boundary; no random split was used.
- Preprocessing matches the existing Random Forest design: training-fitted one-hot encoding for category, numeric lag/count features, and month-of-year sine/cosine values. Target values and target month were not model inputs.
- Gradient Boosting candidates were selected using validation MAE only. The selected model was then refit on train+validation and evaluated on the unchanged test period once.
- Selected Gradient Boosting parameters: `{'n_estimators': 200, 'learning_rate': 0.03, 'max_depth': 3, 'min_samples_leaf': 5}`.
- Existing Random Forest artifact was loaded from `C:\Users\Windows\Downloads\Supplychain\emerging-product-defect\models\regression\category_random_forest.joblib` and not modified. Its test predictions and baseline metrics were recomputed on these same 405 test rows; saved Random Forest metric values were checked against recomputed values.

## Held-out test comparison

All rows below use the same test observations. MAE and RMSE are in report-count units; R² can be negative.

| model | test_rows | test_feature_month_start | test_feature_month_end | mae | rmse | r2 |
| --- | --- | --- | --- | --- | --- | --- |
| previous_6_month_average | 405 | 2024-07 | 2026-09 | 9.4029 | 29.7700 | 0.6384 |
| previous_3_month_average | 405 | 2024-07 | 2026-09 | 9.7794 | 27.9900 | 0.6803 |
| previous_12_month_average | 405 | 2024-07 | 2026-09 | 9.9634 | 32.0611 | 0.5806 |
| gradient_boosting | 405 | 2024-07 | 2026-09 | 10.0748 | 31.4602 | 0.5962 |
| random_forest | 405 | 2024-07 | 2026-09 | 10.1229 | 31.3301 | 0.5995 |

Gradient Boosting improved test MAE relative to Random Forest by 0.048 report-count units.
 Gradient Boosting did not beat the best rolling-average baseline (previous_6_month_average, MAE=9.403).

![Actual versus predicted](figures/gradient_boosting_actual_vs_predicted.png)

![Residual analysis](figures/gradient_boosting_residual_analysis.png)

## Validation tuning

The candidate configuration was selected solely by validation MAE; validation RMSE/R² and test metrics did not select hyperparameters.

| n_estimators | learning_rate | max_depth | min_samples_leaf | validation_mae |
| --- | --- | --- | --- | --- |
| 200 | 0.0300 | 3 | 5 | 4.8026 |
| 200 | 0.0300 | 3 | 3 | 4.8651 |
| 100 | 0.1000 | 3 | 3 | 4.8714 |
| 100 | 0.1000 | 3 | 5 | 4.8855 |
| 200 | 0.1000 | 3 | 3 | 4.9311 |
| 100 | 0.0300 | 3 | 5 | 4.9611 |
| 200 | 0.0300 | 2 | 3 | 5.0664 |
| 200 | 0.0300 | 2 | 5 | 5.0728 |
| 200 | 0.1000 | 3 | 5 | 5.0770 |
| 100 | 0.0300 | 3 | 3 | 5.1050 |
| 100 | 0.1000 | 2 | 5 | 5.1459 |
| 100 | 0.1000 | 2 | 3 | 5.1563 |
| 200 | 0.1000 | 2 | 3 | 5.3257 |
| 100 | 0.0300 | 2 | 5 | 5.4058 |
| 200 | 0.1000 | 2 | 5 | 5.4200 |
| 100 | 0.0300 | 2 | 3 | 5.4358 |

## Feature importance

See [Gradient Boosting feature importance report](gradient_boosting_feature_importance.md) and [full feature importance CSV](gradient_boosting_feature_importance.csv). The plot shows only the top encoded features.

![Feature importance](figures/gradient_boosting_feature_importance.png)

## Limitations

- The category-month observations are only 15 category series and are temporally dependent; the test set is one historical period, not repeated prospective validation.
- The target is a count in a retrospective export. Publication Date was used as an upstream feature-availability proxy, but the export cannot establish exactly what was historically visible or unchanged.
- Complaint totals are report counts, not defect or exposure rates. This experiment provides no recall or safety prediction.

## Files

- Model: `C:\Users\Windows\Downloads\Supplychain\emerging-product-defect\models\regression\category_gradient_boosting.joblib`.
- Comparison: `reports/gradient_boosting_comparison.csv`.
- Validation grid: `reports/gradient_boosting_validation_tuning.csv`.
- Feature importance: `reports/gradient_boosting_feature_importance.csv` and `.md`.

Run `python -m src.gradient_boosting`. Existing outputs are protected; use `--overwrite` only to replace these Gradient Boosting outputs. The existing Random Forest model and reports are never overwritten by this command.
