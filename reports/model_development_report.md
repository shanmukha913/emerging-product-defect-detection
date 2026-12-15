# Step 4 Model Development Report

## Scope

These experiments estimate next-month public report counts and group product-report patterns only. They do not predict recalls, establish defect status, or measure product safety. Complaint counts are not defect rates, and fire/overheating inputs are keyword-derived indicators.

## Regression: category-month next-month report counts

- Input: `data/processed/category_month_features.csv`; 15 categories across 187 feature months in the source panel.
- Usable complete-feature rows: **2,625** of 2,805; 180 rows were excluded because rolling history was unavailable. No values were imputed.
- Split at shared feature-month boundaries (not random rows):
  - Train: 2012-03–2022-04 (1,830 rows).
  - Validation: 2022-05–2024-06 (390 rows).
  - Test: 2024-07–2026-09 (405 rows).
- Hyperparameters were selected by validation MAE only. The selected Random Forest was refit on train+validation, then evaluated once on the final test period.
- The model uses numeric lag/count features, one-hot category encoding fit on training data, and month-of-year sine/cosine features. Neither target month nor any target-derived feature is passed as an input.
- Simple baselines: last available feature-month count, and means of the previous 3, 6, and 12 reported months. Baselines use only information available in each feature row.

### Validation candidate scores

| max_depth | min_samples_leaf | validation_mae | validation_rmse | validation_r2 |
| --- | --- | --- | --- | --- |
| 6 | 5 | 4.637 | 7.925 | 0.927 |
| NA | 5 | 4.670 | 8.125 | 0.924 |
| 12 | 5 | 4.684 | 8.033 | 0.925 |
| 6 | 2 | 4.687 | 7.952 | 0.927 |
| 12 | 2 | 4.772 | 8.137 | 0.923 |
| NA | 2 | 4.823 | 8.237 | 0.921 |

Selected parameters: `{'max_depth': 6, 'min_samples_leaf': 5}`.

### Metrics

MAE and RMSE are in report-count units; R² is descriptive and can be negative.

Validation:

| model | n_rows | mae | rmse | r2 |
| --- | --- | --- | --- | --- |
| previous_12_month_average | 390 | 4.546 | 7.753 | 0.930 |
| random_forest | 390 | 4.637 | 7.925 | 0.927 |
| previous_6_month_average | 390 | 5.029 | 8.619 | 0.914 |
| previous_3_month_average | 390 | 5.196 | 9.219 | 0.902 |
| last_available_month | 390 | 15.382 | 26.689 | 0.176 |

Held-out test:

| model | n_rows | mae | rmse | r2 |
| --- | --- | --- | --- | --- |
| previous_6_month_average | 405 | 9.403 | 29.770 | 0.638 |
| previous_3_month_average | 405 | 9.779 | 27.990 | 0.680 |
| previous_12_month_average | 405 | 9.963 | 32.061 | 0.581 |
| random_forest | 405 | 10.123 | 31.330 | 0.599 |
| last_available_month | 405 | 23.926 | 44.849 | 0.179 |

On this held-out period, Random Forest did not beat the best simple baseline (previous_6_month_average, MAE 9.403); no forecasting advantage is demonstrated.

![Held-out regression metrics](figures/regression_test_metrics.png)

![Held-out monthly total predictions](figures/regression_test_forecasts.png)

### Forecasting limitations

- The 15 category series are few and share common reporting trends; category-month rows are not independent observations.
- Report Date counts are based on a retrospective export. Publication Date was used upstream as an availability proxy, but the snapshot cannot prove historical visibility or that records were unchanged at each cutoff.
- The target is next-month Report Date counts found in this export even if those reports were published later. Publication delays and future updates can therefore affect the retrospective target.
- Latest target month is October 2026; November 2026 Report Date coverage is partial. This cannot be treated as a live forecast validation.
- Evaluate category-level predictions as exploratory counts only; no exposure denominator or non-reporting data is available.

## Clustering: product complaint-pattern groups

- `product_clustering_features.csv` contains **43,827** candidate groups. The clustering fit used the **2,161** groups with at least two reports; **41,666** singleton groups were not used to fit K-Means, but remain in the assignment CSV with an explicit exclusion status and blank cluster.
- Inputs are exactly six raw numeric features: total reports, average monthly reports, monthly report-count standard deviation, known-status injury proportion, fire-keyword proportion, and overheating-keyword proportion. Product candidate IDs/manufacturer/model metadata are excluded from the input matrix.
- The three nonnegative count features were transformed with `log1p`; a `StandardScaler` was fit only to the repeated-report groups used by this unsupervised fit. Previously scaled columns in the input CSV were not used.
- Singleton groups were excluded from fitting because a one-report group has no repeated complaint pattern to compare. No records are deleted: their candidate IDs and `excluded_single_report_candidate_group` status are retained in the assignment CSV.
- K was compared from 2 through 10 using sampled silhouette (up to 5,000 actual candidate rows), full-data Calinski–Harabasz and Davies–Bouldin scores, and inertia. K was selected by highest sampled silhouette, breaking exact ties with lower Davies–Bouldin.

### K diagnostics

| k | inertia | silhouette_sampled | calinski_harabasz | davies_bouldin | smallest_cluster_size | largest_cluster_size |
| --- | --- | --- | --- | --- | --- | --- |
| 2 | 10,547.750 | 0.413 | 494.987 | 1.117 | 195 | 1,966 |
| 3 | 8,774.034 | 0.395 | 515.513 | 1.084 | 183 | 1,794 |
| 4 | 7,196.930 | 0.264 | 576.351 | 1.338 | 183 | 904 |
| 5 | 5,906.541 | 0.293 | 644.209 | 1.181 | 180 | 835 |
| 6 | 4,981.374 | 0.297 | 690.848 | 1.063 | 179 | 707 |
| 7 | 4,608.170 | 0.283 | 651.118 | 1.072 | 170 | 509 |
| 8 | 4,317.549 | 0.288 | 616.094 | 1.146 | 141 | 543 |
| 9 | 4,052.069 | 0.291 | 591.759 | 1.139 | 53 | 498 |
| 10 | 3,821.415 | 0.291 | 571.923 | 1.194 | 53 | 480 |

Selected **K=2**, silhouette=0.4128, Davies–Bouldin=1.1165.
Diagnostic optima do not fully agree: silhouette favors K=2, Calinski–Harabasz favors K=6, and Davies–Bouldin favors K=6. Treat K=2 as a provisional exploratory choice, not a uniquely validated cluster count.

### Selected cluster profiles (original feature means)

| cluster | groups | mean_total_reports | mean_monthly_reports | mean_monthly_std | mean_injury_proportion | mean_fire_keyword_proportion | mean_overheating_keyword_proportion |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 1,966 | 2.894 | 0.165 | 0.322 | 0.203 | 0.464 | 0.042 |
| 1 | 195 | 2.226 | 1.721 | 0.003 | 0.263 | 0.388 | 0.058 |

- Cluster 0 contains 1,966 candidate groups; mean total reports=2.89, mean monthly count=0.165, mean monthly standard deviation=0.322, injury proportion=0.203, fire-keyword proportion=0.464, overheating-keyword proportion=0.042.
- Cluster 1 contains 195 candidate groups; mean total reports=2.23, mean monthly count=1.721, mean monthly standard deviation=0.003, injury proportion=0.263, fire-keyword proportion=0.388, overheating-keyword proportion=0.058.

Cluster descriptions refer only to complaint/report patterns in this export. The profile means above are the original units/proportions; the color-scaled figure is for visual comparison only.

![K-Means diagnostics](figures/kmeans_diagnostics.png)

![K-Means original-feature profiles](figures/kmeans_cluster_profiles.png)

Product manufacturer+model strings are candidate identifiers, not confirmed identities. The initial all-candidate sweep was dominated by single-report groups (41,666 of 43,827) and largely separated their binary injury/keyword profiles; the saved model therefore uses only the explicitly reported repeated-group subset. Even this subset is descriptive and is not evidence of defect, hazard, or recall.

## Saved artifacts

- Regression model: `C:\Users\Windows\Downloads\Supplychain\emerging-product-defect\models\regression\category_random_forest.joblib`.
- Regression metrics: `C:\Users\Windows\Downloads\Supplychain\emerging-product-defect\reports\regression_evaluation.csv`.
- K-Means model plus fitted scaler: `C:\Users\Windows\Downloads\Supplychain\emerging-product-defect\models\clustering\product_kmeans.joblib`.
- Candidate assignments: `C:\Users\Windows\Downloads\Supplychain\emerging-product-defect\data\processed\product_cluster_assignments.csv`.
- K diagnostics: `C:\Users\Windows\Downloads\Supplychain\emerging-product-defect\reports\kmeans_k_diagnostics.csv`.
- Cluster profiles: `C:\Users\Windows\Downloads\Supplychain\emerging-product-defect\reports\kmeans_cluster_profiles.csv`.

Run `python -m src.model_development` from the project root to reproduce these experiments. Existing model outputs are protected; `--overwrite` is required to regenerate them.
