# Exploratory Data Analysis Report

## Dataset overview

- Input: `data/processed/cleaned_incidents.csv` (read-only for this analysis).
- Shape: **70,000 rows × 57 columns**.
- Exact duplicate rows in cleaned data: **0**.
- Report Date range: **2011-03-11 to 2026-11-24** (0 missing/unparsed).
- Publication Date range: **2011-08-24 to 2026-12-11** (0 missing/unparsed).
- Report Date and Publication Date are distinct workflow events. Purchase Date and Date Manufactured are not used as incident dates.

### Column types and missing values

| column | dtype | missing | missing_pct |
| --- | --- | --- | --- |
| (Primary) Victim Severity | str | 0 | 0.000% |
| (Primary) Victim's Age (years) | float64 | 25818 | 36.883% |
| (Primary) Victim's Sex | str | 0 | 0.000% |
| Answer Explanation | str | 37638 | 53.769% |
| Associated Report Numbers | str | 69450 | 99.214% |
| Brand | str | 1957 | 2.796% |
| Category of Submitter | str | 0 | 0.000% |
| City | str | 5225 | 7.464% |
| Company Comments | str | 46276 | 66.109% |
| Damage Description | float64 | 70000 | 100.000% |
| Damage Repaired | str | 68186 | 97.409% |
| Date Manufactured | str | 57016 | 81.451% |
| Have You Contacted The Manufacturer | str | 14781 | 21.116% |
| If Not Do You Plan To | str | 56526 | 80.751% |
| Incident Description | str | 0 | 0.000% |
| Location | str | 0 | 0.000% |
| Manufacturer / Importer / Private Labeler Name | str | 0 | 0.000% |
| Manufacturer Date Code | str | 58194 | 83.134% |
| Model Name or Number | string | 10950 | 15.643% |
| My Relation To The (Primary) Victim | str | 48 | 0.069% |
| Product Category | str | 0 | 0.000% |
| Product Code | str | 0 | 0.000% |
| Product Description | str | 0 | 0.000% |
| Product Sub Category | str | 0 | 0.000% |
| Product Type | str | 2 | 0.003% |
| Product Was Damaged Before Incident | str | 17582 | 25.117% |
| Product Was Modified Before Incident | str | 34054 | 48.649% |
| Publication Date | str | 0 | 0.000% |
| Purchase Date | str | 17450 | 24.929% |
| Purchase Date Is Estimate | str | 45437 | 64.910% |
| Report Date | str | 0 | 0.000% |
| Report No. | string | 0 | 0.000% |
| Retailer | str | 13201 | 18.859% |
| Retailer State | str | 50455 | 72.079% |
| Sent to Manufacturer / Importer / Private Labeler | str | 697 | 0.996% |
| Serial Number | string | 32574 | 46.534% |
| State | str | 0 | 0.000% |
| Submitter Has Product | str | 12920 | 18.457% |
| UPC | string | 53828 | 76.897% |
| ZIP | str | 5830 | 8.329% |
| brand_normalized | str | 2248 | 3.211% |
| date_manufactured | datetime64[us] | 57016 | 81.451% |
| death_reported | boolean | 0 | 0.000% |
| fire_related | boolean | 0 | 0.000% |
| injury_reported | boolean | 2062 | 2.946% |
| injury_severity_normalized | str | 0 | 0.000% |
| manufacturer_normalized | str | 0 | 0.000% |
| model_normalized | string | 12355 | 17.650% |
| overheating_related | boolean | 0 | 0.000% |
| product_category | str | 0 | 0.000% |
| product_identifier_status | str | 0 | 0.000% |
| product_key_candidate | string | 12656 | 18.080% |
| publication_date | datetime64[us] | 0 | 0.000% |
| purchase_date | datetime64[us] | 17450 | 24.929% |
| report_date | datetime64[us] | 0 | 0.000% |
| sent_to_manufacturer_date | datetime64[us] | 697 | 0.996% |
| upc_normalized | string | 59615 | 85.164% |

Missingness below reflects the cleaned CSV as loaded for EDA; missing values are not imputed.

### Distinct values

- Product categories: **15**.
- Normalized manufacturer names: **10,527**.
- Normalized model values (including placeholders converted to missing): **46,613**.
- Nonmissing manufacturer+model candidate keys: **47,240** (not verified product IDs).

### Preprocessing limitations carried into EDA

**Identifier quality**
- Records missing both normalized manufacturer and model: 0.
- Records missing manufacturer: 0.
- Records missing model: 12,355.
- Records with an unreliable size/shape-only model value: 301.
- Records with a nonmissing candidate key: 57,344.
- Distinct manufacturer+model candidate keys: 47,240.
- Candidate keys ambiguous across multiple nonblank brands or categories: 1,844 (7,921 records flagged).
Manufacturer + model is not a guaranteed unique product identifier. Repeated keys are retained as separate incident reports; candidate keys with multiple brands/categories are flagged for review, and remaining candidate keys must not be interpreted as verified product identities.

**Date validation**
| Source field | Parsed feature | Parse failures among nonblank source values | Missing parsed dates | Parsed range |
|---|---|---:|---:|---|
| `Report Date` | `report_date` | 0 | 0 | 2011-03-11 to 2026-11-24 |
| `Publication Date` | `publication_date` | 0 | 0 | 2011-08-24 to 2026-12-11 |
| `Sent to Manufacturer / Importer / Private Labeler` | `sent_to_manufacturer_date` | 0 | 697 | 2011-07-29 to 2026-11-27 |
| `Date Manufactured` | `date_manufactured` | 0 | 57,016 | 1900-01-01 to 2026-11-11 |
| `Purchase Date` | `purchase_date` | 0 | 17,450 | 1911-02-12 to 2026-11-20 |

**Readiness**
The output is ready for exploratory data analysis of complaint timing, category, severity, and text-derived signals, with the identifier and temporal caveats above. It is not a verified product-level training set and does not establish that any complaint proves a defect.

## Category analysis

- Highest-count category: **Kitchen (24,930)**.
- Report counts describe reports in this public snapshot, not category-level defect rates or product exposure.

| product_category | reports |
| --- | --- |
| Kitchen | 24930 |
| Home Maintenance and Structures | 11649 |
| Furniture, Furnishings & Decorations | 5945 |
| Electronics | 5458 |
| Baby | 5398 |
| Sports and Recreation | 4494 |
| Toys & Children | 3548 |
| Yard & Garden | 3309 |
| Clothing and Accessories | 1810 |
| Personal Care | 1214 |

![Top 10 categories](figures/top_10_categories.png)

## Time-based analysis

- Reports with parseable Report Date: 70,000.
- Monthly bins covering observed range: 189; observed reports counted in bins: 70,000.
- Highest individual report month: **2026-10 (1,167)**.
- Highest calendar month-of-year across the available dataset: **October (6,710 reports across available years)**.
- Highest report year: **2026 (7,604)**.
- Latest observed month is partial or cannot be confirmed complete; latest year is incomplete/partial. Comparisons with full prior years/months require care.

Top monthly bins:

| report_month | reports |
| --- | --- |
| 2026-10 | 1167 |
| 2026-09 | 896 |
| 2026-07 | 757 |
| 2026-11 | 736 |
| 2026-06 | 718 |
| 2026-05 | 685 |
| 2026-08 | 685 |
| 2012-01 | 676 |
| 2012-02 | 656 |
| 2013-01 | 649 |

Top annual counts:

| report_year | reports |
| --- | --- |
| 2026 | 7604 |
| 2012 | 6837 |
| 2013 | 5186 |
| 2014 | 4957 |
| 2025 | 4596 |
| 2015 | 4381 |
| 2017 | 4188 |
| 2016 | 4140 |
| 2024 | 4029 |
| 2021 | 3940 |

![Monthly report counts](figures/monthly_report_trend.png)

![Yearly report counts](figures/yearly_report_trend.png)

Counts use Report Date. They measure when reports were dated in the source, not when product failures occurred; they are not actual defect occurrence rates. Publication Date was analyzed separately and is not substituted for Report Date.

## Severity and narrative indicators

- Injury-reported indicator: 22,791 true, 45,147 false, 2,062 missing.
- Death-reported indicator: 348 true, 69,652 false, 0 missing.
- Fire-related keyword indicator: 26,261 reports.
- Overheating-related keyword indicator: 2,612 reports.
- Fire/overheating are keyword flags over free-text incident descriptions. They may include contextual or negated mentions and are not verified hazard labels.

| severity | reports |
| --- | --- |
| incident, no injury | 40925 |
| injury, no first aid or medical attention received | 6766 |
| injury, first aid received by non-medical professional | 6691 |
| no incident, no injury | 4222 |
| injury, seen by medical professional | 3877 |
| injury, emergency department treatment received | 2646 |
| injury, level of care not known | 1797 |
| unspecified | 1714 |
| injury, hospital admission | 1014 |
| death | 348 |

![Severity distribution](figures/injury_severity_distribution.png)

![Fire and overheating indicators](figures/fire_overheating_indicators.png)

### Severity by category (top 10 categories by volume)

| product_category | reports | injury_reports | known_injury_status | deaths | injury_pct_of_known_status |
| --- | --- | --- | --- | --- | --- |
| Kitchen | 24930 | 5027 | 24189 | 9 | 20.78 |
| Home Maintenance and Structures | 11649 | 3288 | 11206 | 46 | 29.34 |
| Furniture, Furnishings & Decorations | 5945 | 2125 | 5737 | 81 | 37.04 |
| Electronics | 5458 | 1763 | 5311 | 6 | 33.20 |
| Baby | 5398 | 3089 | 5206 | 98 | 59.34 |
| Sports and Recreation | 4494 | 2210 | 4372 | 75 | 50.55 |
| Toys & Children | 3548 | 1575 | 3493 | 8 | 45.09 |
| Yard & Garden | 3309 | 923 | 3227 | 15 | 28.60 |
| Clothing and Accessories | 1810 | 1334 | 1798 | 1 | 74.19 |
| Personal Care | 1214 | 561 | 1203 | 1 | 46.63 |

Injury percentages use records with a nonmissing injury indicator as the denominator (shown as `known_injury_status`); the percentage column is `injury_pct_of_known_status`. These are descriptive report proportions and do not adjust for sales, usage, or reporting propensity.

## Product and manufacturer analysis

- Highest-count normalized manufacturer: **sears holdings management corporation (4,220)**.

| manufacturer_normalized | reports |
| --- | --- |
| sears holdings management corporation | 4220 |
| whirlpool corporation | 3589 |
| samsung electronics america, inc. (sea) | 3580 |
| electrolux/white consolidated | 3326 |
| ge appliances, a haier company | 1701 |
| lg electronics, usa | 1633 |
| zuru inc. | 1448 |
| ge appliances & lighting | 1357 |
| conair corporation | 1088 |
| walmart stores inc. | 773 |

![Top 10 manufacturers](figures/top_10_manufacturers.png)

- Records in identifier status `candidate_only` with nonmissing candidate keys: 49,423.
- Candidate keys after excluding ambiguous/unreliable statuses: 45,396.
- Such keys with multiple reports: 2,197; with reports across multiple Report Date months: 2,093.
- Candidate groups marked `ambiguous_candidate_key`: 7,921 reports.

| product_key | reports | months |
| --- | --- | --- |
| samsung electronics america, inc. (sea)\|\|rf263beaesr | 43 | 30 |
| samsung electronics america, inc. (sea)\|\|rf28hfedbsr/aa | 32 | 20 |
| samsung electronics america, inc. (sea)\|\|rf28hfedbsr | 25 | 19 |
| samsung electronics america, inc. (sea)\|\|smh9187st | 20 | 17 |
| samsung electronics america, inc. (sea)\|\|rf4287hars | 19 | 19 |
| sears holdings management corporation\|\|790.96009601 | 18 | 18 |
| sony electronics\|\|np-fx110 | 18 | 17 |
| sears holdings management corporation\|\|790.92803010 | 17 | 14 |
| samsung electronics america, inc. (sea)\|\|rf28hdedbsr | 17 | 13 |
| samsung electronics america, inc. (sea)\|\|ne59j7630ss | 16 | 16 |

Model-level summaries above include only manufacturer+model candidate keys marked `candidate_only`; ambiguous and unreliable model identifiers are excluded. These keys still are not independently validated product identities. No approximate product-name merging was used.

## EDA findings and future feature candidates

1. The dataset contains 70,000 published consumer reports across 15 categories; the largest category and manufacturer by report volume are Kitchen (24,930) and sears holdings management corporation (4,220).
2. Report counts span 2011-03-11 to 2026-11-24; the largest individual month and year are 2026-10 (1,167) and 2026 (7,604).
3. There are 45,396 non-ambiguous manufacturer+model candidate groups available for descriptive analysis, but only 2,093 span multiple report months; group identity still requires validation.
4. Potential later features, subject to leakage review: report counts by category/model-candidate and Report Date; severity mix; distinct report counts; and conservative narrative indicators. For historical availability, Publication Date is the more relevant timestamp, but a snapshot does not prove what was visible or unchanged at each past cutoff.

## Suitability and limitations

- **Monthly report-count forecasting:** a monthly time series can be constructed and is useful for exploratory trend analysis. This EDA does not validate forecastability. Reporting practices, publication delays, changing dataset coverage, partial latest periods, and no exposure denominator mean counts should not be presented as defect rates.
- **K-Means product groups:** there are candidate manufacturer+model groups, but conflicting brand/category values and self-reported model identifiers mean they are not reliable confirmed products. EDA is adequate to evaluate group quality; clustering should wait until feature scaling, category encoding, identifier validation, and inclusion rules are designed.
- Consumer submissions are self-selected, and a complaint does not prove a product is defective. No recall labels were used.
- Fire/overheating keyword features and candidate keys are signals for analysis only, not verified outcomes or product identities.

## Run and outputs

Run `python -m src.eda` from the project directory. Charts are saved under `reports/figures/`; this report is `reports/eda_report.md`. No cleaned or raw data files are modified.
