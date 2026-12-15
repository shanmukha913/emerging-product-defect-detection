# Gradient Boosting Feature Importance

Importances are impurity-based feature importance values from the final Gradient Boosting model fit on training plus validation rows. They indicate how the fitted model used its encoded inputs; they do not establish causal importance or generalizable predictors.

- Test period: 2024-07–2026-09.
- Selected parameters: `{'n_estimators': 200, 'learning_rate': 0.03, 'max_depth': 3, 'min_samples_leaf': 5}`.
- Model artifact: `C:\Users\Windows\Downloads\Supplychain\emerging-product-defect\models\regression\category_gradient_boosting.joblib`.

## Top 20 encoded features

| encoded_feature | feature_group | importance |
| --- | --- | --- |
| numeric__complaint_count_previous_12_months | complaint_count_previous_12_months | 0.6165 |
| numeric__complaint_count_previous_6_months | complaint_count_previous_6_months | 0.1162 |
| numeric__complaint_count_previous_3_months | complaint_count_previous_3_months | 0.0981 |
| numeric__fire_related_report_count_previous_month | fire_related_report_count_previous_month | 0.0481 |
| numeric__complaint_count_previous_month | complaint_count_previous_month | 0.0395 |
| category__product_category_Kitchen | product_category | 0.0257 |
| category__product_category_Home Maintenance and Structures | product_category | 0.0142 |
| numeric__complaint_count_growth_6_months | complaint_count_growth_6_months | 0.0097 |
| numeric__current_month_complaint_count_available | current_month_complaint_count_available | 0.0075 |
| numeric__month_of_year_cos | calendar_seasonality | 0.0052 |
| numeric__complaint_count_growth_1_month | complaint_count_growth_1_month | 0.0045 |
| numeric__month_of_year_sin | calendar_seasonality | 0.0039 |
| numeric__overheating_related_report_count_previous_month | overheating_related_report_count_previous_month | 0.0026 |
| numeric__complaint_count_growth_3_months | complaint_count_growth_3_months | 0.0025 |
| numeric__injury_report_count_previous_month | injury_report_count_previous_month | 0.0020 |
| numeric__current_month_fire_related_report_count_available | current_month_fire_related_report_count_available | 0.0014 |
| numeric__current_month_overheating_report_count_available | current_month_overheating_report_count_available | 0.0008 |
| numeric__current_month_injury_report_count_available | current_month_injury_report_count_available | 0.0007 |
| category__product_category_Furniture, Furnishings & Decorations | product_category | 0.0005 |
| category__product_category_Clothing and Accessories | product_category | 0.0003 |

Category one-hot features are separate encoded columns. Month-of-year sine/cosine features represent known calendar seasonality. See the CSV for the complete ordered importance table.
