# Simple Category Early-Warning Report

## Purpose

This exploratory mechanism flags category-months whose publicly recorded complaint-report count is unusually high relative to that category's recent history. It is an investigation prompt only; it does not identify confirmed defects, unsafe products, or recalls.

## Data inspected

- Cleaned incident rows: **70,000** across **15** categories.
- Report Date range: **2011-03-11 to 2026-11-24** (189 calendar months).
- Latest month in the snapshot: **2026-11**. It is incomplete because the latest Report Date is before month end; alerts for it are not evaluated.
- The first month, **2011-03**, is partial because the earliest Report Date is after month start. Partial boundary months do not provide full historical observations.
- Built **2,835** category-month rows. **1,196** category-months had no matching reports published by that month's cutoff and remain missing (not set to zero).
- Existing `category_month_features.csv` cross-check: 2,730 current-month values checked, 0 mismatches; 2,715 prior-six-month sums checked, 0 mismatches.

## How the threshold works

For a category and month, the mechanism calculates:

```text
threshold = average(report counts in the previous 6 calendar months)
          + 2 × standard deviation(of those 6 monthly counts)
```

The standard deviation uses the sample estimate (`ddof=1`).

- Only months before the month being evaluated are used. The current month is never included in its own average or standard deviation.
- The implementation requires six preceding complete calendar months with observed category counts. If one or more months have no matching reports available by the evaluated month's cutoff, that history window is insufficient rather than filling the missing month with zero.
- Partial first/latest boundary months are not counted as complete historical observations.
- Monthly counts are calculated from Report Date, while Publication Date is used as an as-of cutoff: only reports published on or before the evaluated month's end can contribute. This reduces future-publication leakage, but the retrospective snapshot cannot prove exactly what was historically visible or whether records were later edited.
- `Investigation alert` means the current available report count is strictly greater than the threshold. `Normal` means it is at or below the threshold. Incomplete months, months with no matching current reports available by the cutoff, and windows with insufficient history are not called normal.
- The boundary months are flagged incomplete based on the earliest/latest observed Report Dates. Calendar completeness between those boundaries cannot be independently verified from this export.

## Results

- Historical threshold crossings: **1** category-months.
- `Normal`: **1,504** evaluated category-months.
- `Insufficient history`: **759** category-months.
- `Not evaluated` (boundary month or no matching current-month reports): **571** category-months.
- A category-month with no matching report rows available by its cutoff is left missing and labeled `no_reports_available_by_cutoff`; a later publication may add reports to that Report Date month. It is not interpreted as zero real-world incidents.

Investigation alerts by category:

| product_category | investigation_alerts |
| --- | --- |
| Fuel, Lighters and Fireworks | 1 |

Alert details:

| product_category | month | monthly_report_count | historical_6_month_average | historical_6_month_std | investigation_threshold |
| --- | --- | --- | --- | --- | --- |
| Fuel, Lighters and Fireworks | 2026-07 | 17 | 4.667 | 2.066 | 8.798 |

Latest month status:

| product_category | monthly_report_count | investigation_threshold | alert_level | assessment_status |
| --- | --- | --- | --- | --- |
| Baby | 136 | 571.073 | Not evaluated | incomplete_boundary_month |
| Clothing and Accessories | 5 | 20.672 | Not evaluated | incomplete_boundary_month |
| Containers & Packaging | 3 | 28.382 | Not evaluated | incomplete_boundary_month |
| Drywall | <NA> | NA | Not evaluated | incomplete_boundary_month |
| Electronics | 25 | 94.709 | Not evaluated | incomplete_boundary_month |
| Fuel, Lighters and Fireworks | 1 | 20.212 | Not evaluated | incomplete_boundary_month |
| Furniture, Furnishings & Decorations | 17 | 69.882 | Not evaluated | incomplete_boundary_month |
| Hobby | 1 | 9.786 | Not evaluated | incomplete_boundary_month |
| Home Maintenance and Structures | 21 | 131.396 | Not evaluated | incomplete_boundary_month |
| Kitchen | 79 | 235.531 | Not evaluated | incomplete_boundary_month |
| Personal Care | 5 | 28.317 | Not evaluated | incomplete_boundary_month |
| Products at Public Facilities | <NA> | NA | Not evaluated | incomplete_boundary_month |
| Sports and Recreation | 11 | 105.345 | Not evaluated | incomplete_boundary_month |
| Toys & Children | 11 | 61.939 | Not evaluated | incomplete_boundary_month |
| Yard & Garden | 3 | 34.152 | Not evaluated | incomplete_boundary_month |

![Monthly counts and alerts](figures/early_warning_monthly_counts.png)

![Historical alert counts by category](figures/early_warning_alert_summary.png)

## Interpretation and limitations

- An alert says only that the number of reports visible in this export crossed a simple historical threshold. It is a reason for human review, not a statistical guarantee.
- Public reports are self-selected and are not adjusted for product sales, exposure, or changing submission/publication practices.
- Injury values, fire keywords, and overheating keywords are not used to trigger these category-level alerts. This mechanism only compares report counts.
- No complaint report proves a product is defective, and the mechanism does not predict recalls.
- Because the input is a retrospective snapshot, publication dates are an availability proxy, not a version history. Historical alerts should not be presented as if they were real-time alerts generated at the time.

## Outputs

- Results: `data/processed/early_warning_results.csv`.
- Figures: `reports/figures/early_warning_monthly_counts.png` and `reports/figures/early_warning_alert_summary.png`.
- Re-run from the project root with `python -m src.early_warning`. Existing outputs are protected unless `--overwrite` is explicitly supplied; that flag replaces only this step's CSV, report, and figures.
