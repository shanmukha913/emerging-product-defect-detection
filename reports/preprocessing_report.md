# Preprocessing Report

## Scope

This step cleans SaferProducts incident reports only. It does not train a model, merge records, or use CPSC recalls as verified product labels. Original product and incident description text, original manufacturer/model/UPC fields, and source date strings are retained. Cleaned dates and normalized identifiers are stored in separate feature columns.

- Input: `C:\Users\Windows\Downloads\Supplychain\emerging-product-defect\data\raw\saferproducts_extracted\IncidentReports.csv` (CP1252; one leading disclaimer line skipped).
- Output: `C:\Users\Windows\Downloads\Supplychain\emerging-product-defect\data\processed\cleaned_incidents.csv`.

## Record accounting

- Source records loaded: 70,000.
- Exact duplicate rows removed (keeping first copy): 0.
- Records retained: 70,000.
- Records removed: 0.
- Retention check: 70,000 retained + 0 removed = 70,000 loaded.
- Duplicate rows after cleaning: 0.

No other records were dropped or imputed. Blank cells remain missing; placeholder handling is applied only to added normalized identity/category/severity fields. Original source values remain available alongside normalized columns.

## Transformations and features

- Manufacturer, brand, model, and UPC normalized features use Unicode NFKC, lowercase/casefold, and collapsed whitespace. Common explicit placeholders (including blank, Unknown, N/A, and variants) become missing in normalized fields. Original fields are preserved; punctuation, leading zeros, and source spelling are not modified in those fields.
- Added `product_category` (trimmed source category), `manufacturer_normalized`, `brand_normalized`, `model_normalized`, `upc_normalized`, `injury_severity_normalized`, and `product_key_candidate` (normalized manufacturer + model, only when both are present). Candidate keys are not verified identities and were not used to merge rows.
- Source date strings are preserved. Added `report_date`, `publication_date`, `sent_to_manufacturer_date`, `date_manufactured`, and `purchase_date` as separate datetime features in memory. In the CSV they are serialized as ISO `YYYY-MM-DD` values (blank when missing), so reload them with `pandas.to_datetime`. Report and publication dates remain distinct.
- Added nullable `injury_reported` and `death_reported` based on explicit `(Primary) Victim Severity` values. Unknown/unmapped severity remains missing rather than being treated as no injury.
- Added `fire_related` and `overheating_related` as transparent keyword indicators over `Incident Description`. They are text-derived triage signals, not validated hazard labels or proof a product is defective.

## Identifier quality

- Records missing both normalized manufacturer and model: 0.
- Records missing manufacturer: 0.
- Records missing model: 12,355.
- Records with an unreliable size/shape-only model value: 301.
- Records with a nonmissing candidate key: 57,344.
- Distinct manufacturer+model candidate keys: 47,240.
- Candidate keys ambiguous across multiple nonblank brands or categories: 1,844 (7,921 records flagged).

Manufacturer + model is not a guaranteed unique product identifier. Repeated keys are retained as separate incident reports; candidate keys with multiple brands/categories are flagged for review, and remaining candidate keys must not be interpreted as verified product identities.

## Date validation

| Source field | Parsed feature | Parse failures among nonblank source values | Missing parsed dates | Parsed range |
|---|---|---:|---:|---|
| `Report Date` | `report_date` | 0 | 0 | 2011-03-11 to 2026-11-24 |
| `Publication Date` | `publication_date` | 0 | 0 | 2011-08-24 to 2026-12-11 |
| `Sent to Manufacturer / Importer / Private Labeler` | `sent_to_manufacturer_date` | 0 | 697 | 2011-07-29 to 2026-11-27 |
| `Date Manufactured` | `date_manufactured` | 0 | 57,016 | 1900-01-01 to 2026-11-11 |
| `Purchase Date` | `purchase_date` | 0 | 17,450 | 1911-02-12 to 2026-11-20 |

## Feature and post-cleaning validation

- Category values present: 15.
- Injury reported true/false/missing: 22,791 / 45,147 / 2,062.
- Death reported true/false/missing: 348 / 69,652 / 0.
- Fire-related keyword indicator true/false/missing: 26,261 / 43,739 / 0.
- Overheating-related keyword indicator true/false/missing: 2,612 / 67,388 / 0.
- Missing values after cleaning: 967,694 across all retained source and derived columns; missingness is preserved rather than imputed.

| Column | Missing after cleaning | Missing % |
|---|---:|---:|
| `Report No.` | 0 | 0.000% |
| `Report Date` | 0 | 0.000% |
| `Sent to Manufacturer / Importer / Private Labeler` | 697 | 0.996% |
| `Publication Date` | 0 | 0.000% |
| `Category of Submitter` | 0 | 0.000% |
| `Product Description` | 0 | 0.000% |
| `Product Category` | 0 | 0.000% |
| `Product Sub Category` | 0 | 0.000% |
| `Product Type` | 2 | 0.003% |
| `Product Code` | 0 | 0.000% |
| `Manufacturer / Importer / Private Labeler Name` | 0 | 0.000% |
| `Brand` | 1,937 | 2.767% |
| `Model Name or Number` | 10,748 | 15.354% |
| `Serial Number` | 31,128 | 44.469% |
| `UPC` | 53,828 | 76.897% |
| `Date Manufactured` | 57,016 | 81.451% |
| `Manufacturer Date Code` | 57,427 | 82.039% |
| `Retailer` | 13,170 | 18.814% |
| `Retailer State` | 50,455 | 72.079% |
| `Purchase Date` | 17,450 | 24.929% |
| `Purchase Date Is Estimate` | 45,437 | 64.910% |
| `Incident Description` | 0 | 0.000% |
| `City` | 5,224 | 7.463% |
| `State` | 0 | 0.000% |
| `ZIP` | 5,829 | 8.327% |
| `Location` | 0 | 0.000% |
| `(Primary) Victim Severity` | 0 | 0.000% |
| `(Primary) Victim's Sex` | 0 | 0.000% |
| `My Relation To The (Primary) Victim` | 48 | 0.069% |
| `(Primary) Victim's Age (years)` | 25,818 | 36.883% |
| `Submitter Has Product` | 12,920 | 18.457% |
| `Product Was Damaged Before Incident` | 17,582 | 25.117% |
| `Damage Description` | 70,000 | 100.000% |
| `Damage Repaired` | 68,186 | 97.409% |
| `Product Was Modified Before Incident` | 34,054 | 48.649% |
| `Have You Contacted The Manufacturer` | 14,781 | 21.116% |
| `If Not Do You Plan To` | 56,526 | 80.751% |
| `Answer Explanation` | 37,606 | 53.723% |
| `Company Comments` | 46,276 | 66.109% |
| `Associated Report Numbers` | 69,450 | 99.214% |
| `manufacturer_normalized` | 0 | 0.000% |
| `brand_normalized` | 2,248 | 3.211% |
| `model_normalized` | 12,355 | 17.650% |
| `upc_normalized` | 59,615 | 85.164% |
| `product_category` | 0 | 0.000% |
| `injury_severity_normalized` | 0 | 0.000% |
| `report_date` | 0 | 0.000% |
| `sent_to_manufacturer_date` | 697 | 0.996% |
| `publication_date` | 0 | 0.000% |
| `date_manufactured` | 57,016 | 81.451% |
| `purchase_date` | 17,450 | 24.929% |
| `injury_reported` | 2,062 | 2.946% |
| `death_reported` | 0 | 0.000% |
| `fire_related` | 0 | 0.000% |
| `overheating_related` | 0 | 0.000% |
| `product_key_candidate` | 12,656 | 18.080% |
| `product_identifier_status` | 0 | 0.000% |

## Readiness

The output is ready for exploratory data analysis of complaint timing, category, severity, and text-derived signals, with the identifier and temporal caveats above. It is not a verified product-level training set and does not establish that any complaint proves a defect.
