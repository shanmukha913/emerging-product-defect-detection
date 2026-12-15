# Feature Engineering Report

## Scope and input

- This step prepares monthly complaint-count features and scaled clustering inputs only. No Random Forest, K-Means, recall-labeling, or dashboard work was performed.
- Input: `C:\Users\Windows\Downloads\Supplychain\emerging-product-defect\data\processed\cleaned_incidents.csv`.
- Cleaned records read: **70,000**.
- Report Date range: **2011-03-11 to 2026-11-24**.
- Publication Date range: **2011-08-24 to 2026-12-11**.
- Report Date parse errors: 0; missing Report Dates: 0; missing Publication Dates: 0.
- The latest Report Date month, **2026-11**, is partial in this export. The final target month is limited to **2026-10**, the prior month with later Report Dates observed; this is provisional completeness, not a publisher guarantee.

Prior reports reviewed:
- `C:\Users\Windows\Downloads\Supplychain\emerging-product-defect\reports\preprocessing_report.md`: read.
- `C:\Users\Windows\Downloads\Supplychain\emerging-product-defect\reports\eda_report.md`: read.
- `C:\Users\Windows\Downloads\Supplychain\emerging-product-defect\reports\updated_feasibility_report.md`: read.

## Product and category groups

- Product candidate groups meeting `product_identifier_status == candidate_only`: **45,396**. They are exact normalized manufacturer+model candidate keys, not verified products.
- Product records excluded from product grouping by identifier status: **20,577**.
- Ambiguous candidate keys and unreliable/missing model identifiers are excluded from product-level outputs. All dated records with a category remain in category-level fallback outputs.
- No report IDs, product names, manufacturer strings, or group identifiers are encoded as numeric model inputs. Candidate identifiers and category names are retained only as metadata.

| Identifier status | Records |
|---|---:|
| `ambiguous_candidate_key` | 7,921 |
| `candidate_only` | 49,423 |
| `missing_model` | 12,355 |
| `unreliable_model_identifier` | 301 |

## Product-month and category-month datasets

- Product-month rows written: **4,297,838** across **44,473** eligible candidate groups.
- Product-month rows with all numeric predictors available: **4,283,754**; eligible groups represented in those rows: **44,473**.
- Category-month rows written: **2,805** across **15** categories.
- Category-month rows with all numeric predictors available: **2,625**.
- Both panels use `feature_month` and `target_month`; the target is `next_month_complaint_count`, the next month's Report Date count from the retrospective export.
- Product next-month targets: **3,617 positive-count rows** and **4,294,221 zero-count rows** (99.916% zero; maximum count 5). Category targets: **2,459 positive-count rows** and **346 zero-count rows** (maximum count 545).
- A zero target means no matching report with that Report Date month appears in this export; it does not mean there were no complaints, defects, or safety issues.

### Monthly predictors created

- Complaint counts in the previous 1, 3, 6, and 12 calendar months.
- Complaint-count changes versus the immediately preceding month, preceding 3-month window, and preceding 6-month window. These are absolute count differences, not percentage growth.
- Current feature-month complaint, injury, fire-keyword, and overheating-keyword counts, plus prior-month injury/fire/overheating counts.
- For each feature month, input records are limited to Report Dates through that month and Publication Dates on or before that month's end. Publication Date is used as a retrospective availability proxy, not proof of exactly what was historically visible or unchanged.
- Records with no Publication Date cannot contribute to input features. Future target counts use all matching Report Date records in the retrospective export, regardless of when those target-month reports were published.
- Months with no matching published reports inside observed coverage are recorded as zero counts. Windows before the export's first Report Date or feature months before its first Publication Date remain missing, not zero-filled.

### Missing values in monthly outputs

| dataset | column | missing_cells |
| --- | --- | --- |
| Product-month | current_month_complaint_count_available | 254 |
| Product-month | current_month_injury_report_count_available | 254 |
| Product-month | current_month_fire_related_report_count_available | 254 |
| Product-month | current_month_overheating_report_count_available | 254 |
| Product-month | complaint_count_previous_month | 254 |
| Product-month | complaint_count_previous_3_months | 254 |
| Product-month | complaint_count_previous_6_months | 837 |
| Product-month | complaint_count_previous_12_months | 14,084 |
| Product-month | injury_report_count_previous_month | 254 |
| Product-month | fire_related_report_count_previous_month | 254 |
| Product-month | overheating_related_report_count_previous_month | 254 |
| Product-month | complaint_count_growth_1_month | 254 |
| Product-month | complaint_count_growth_3_months | 837 |
| Product-month | complaint_count_growth_6_months | 14,084 |
| Category-month | current_month_complaint_count_available | 75 |
| Category-month | current_month_injury_report_count_available | 75 |
| Category-month | current_month_fire_related_report_count_available | 75 |
| Category-month | current_month_overheating_report_count_available | 75 |
| Category-month | complaint_count_previous_month | 75 |
| Category-month | complaint_count_previous_3_months | 75 |
| Category-month | complaint_count_previous_6_months | 90 |
| Category-month | complaint_count_previous_12_months | 180 |
| Category-month | injury_report_count_previous_month | 75 |
| Category-month | fire_related_report_count_previous_month | 75 |
| Category-month | overheating_related_report_count_previous_month | 75 |
| Category-month | complaint_count_growth_1_month | 75 |
| Category-month | complaint_count_growth_3_months | 90 |
| Category-month | complaint_count_growth_6_months | 180 |

Missing history in early windows is retained as missing; it is not imputed. Fire and overheating counts are text-keyword signals, not verified hazard labels. Complaint totals are report counts, not defect rates.

## Clustering feature datasets

- Product candidate groups: **45,002** summarized; **43,827** have complete numeric features and were scaled; **1,175** were excluded from the K-Means-ready output because at least one required ratio was unavailable.
- Category groups: **15** summarized; **15** have complete numeric features and were scaled.
- Each clustering dataset contains total complaints, average monthly complaints, monthly complaint-count standard deviation, injury proportion among reports with known injury status, and fire/overheating keyword proportions.
- Count features are `log1p` transformed and all six numeric inputs are standardized using Scikit-learn `StandardScaler`. Raw values and transformed/scaled values are included; string identifiers/category labels are metadata and must not be passed to K-Means.
- Product average and variability use the calendar span from each candidate group's first to last observed report month, with zero-count gaps inside that span. Category averages and variability use the complete Report Date month range through the last complete month.
- The latest partial Report Date month is excluded from clustering summaries. Standardization was fit to these prepared rows; refit the scaler on each training fold when doing future chronological evaluation.

## Validation

| Check | Product-month | Category-month |
|---|---:|---:|
| Duplicate group-month rows | 0 | 0 |
| Infinite numeric values | 0 | 0 |
| Chronological order | passed | passed |
| Target is exactly next calendar month | passed | passed |
| Future input information | Filtered to Report Date and Publication Date cutoff | Filtered to Report Date and Publication Date cutoff |

The feature builder asserts that predictor reports and their publication-month cutoffs do not exceed `feature_month`; target counts are calculated separately from the next Report Date month. Product candidate identity and publication history remain retrospective snapshot limitations.

## Feasibility and recommendation

- **Random Forest Regression:** a next-month report-count target is constructible, but the product panel has an extremely sparse target (almost all zero rows), so a product-level Random Forest is not a defensible first choice. The category-month dataset is the more defensible exploratory count-forecasting fallback because categories are more stable than self-reported manufacturer+model keys; however, 15 categories still provide few independent series and require chronological baseline comparisons.
- Neither table supports a claim about defect rates, safety, or recall probability. The retrospective export cannot prove historical availability of every record/field, and the target counts are finalized snapshot Report Date counts.
- **K-Means:** product clustering is technically feasible on the scaled candidate-group numeric features, with substantial identity uncertainty. Treat clusters as complaint-pattern groups for triage only, not confirmed products. Category clustering has just 15 groups and is suitable only for coarse exploratory comparison.
- Recommended next phase: inspect these files and feature distributions, establish chronological training/validation/test periods, and compare simple count baselines before any model. Keep the final partial month excluded and fit scaling only on training data during evaluation.

## Output files

- `data/processed/product_month_features.csv`.
- `data/processed/category_month_features.csv`.
- `data/processed/product_clustering_features.csv`.
- `data/processed/category_clustering_features.csv`.
- `reports/feature_engineering_report.md`.

Run from the project root with `python -m src.feature_engineering`. Existing outputs are not overwritten unless `--overwrite` is supplied.
