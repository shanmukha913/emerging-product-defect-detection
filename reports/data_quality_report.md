# Data Quality Report

Analysis was run on the local files. Empty CSV cells are counted as missing; literal placeholder text is preserved and excluded only where identifier usability is measured. The original `SPDB.zip` was read-only; extracted files were byte-verified against the archive. IncidentReports.csv's first disclaimer row is not a report record and was skipped when reading the following CSV header and records.

## Local sources and SPDB.zip contents

- CPSC input: `data/raw/cpsc_recalls.csv` (10,178 records).
- SaferProducts archive: `data/raw/SPDB.zip` (39,266,826 bytes).
- Extraction directory: `data/raw/saferproducts_extracted/`.

| Archive member | Format | Encoding | Uncompressed bytes | ZIP compressed bytes |
|---|---|---|---:|---:|
| `Disclaimer.txt` | plain text | `utf-8` | 262 | 181 |
| `IncidentReports.csv` | CSV | `cp1252` | 99,669,435 | 36,142,841 |
| `Recalls.csv` | CSV | `cp1252` | 10,088,594 | 3,123,250 |

### Supporting SaferProducts Recalls.csv sections

- 1 data rows; columns: `Title`, `Date`, `Summary`, `Repair Number`.
- 10,126 data rows; columns: `Title`, `Date`, `Summary`, `Recall Number`, `Recall URL`.
- No separate data dictionary or lookup-table file was present among the three archive members.

## CPSC recalls dataset

### CPSC recalls

- Records: 10,178
- Exact duplicate rows: 7
- Unique report numbers: not available
- Recall-number records: 10,175; distinct recall numbers: 10,151.
- Distinct nonblank source product-name values: 9123 (`Name of product`)
- Unique manufacturer values: 2570 (`Manufacturers`)
- Unique category values: None (`None`)

- Model field: `None`; 0 non-empty; 0 non-placeholder values; 0 distinct values after case/whitespace normalization (0.000% of records).
- UPC field: `None`; 0 non-empty; 0 non-placeholder values; 0 distinct values after case/whitespace normalization (0.000% of records).

| Column | Analysis dtype | Missing | Missing % |
|---|---:|---:|---:|
| `Recall Number` | `string` | 3 | 0.029% |
| `Product Safety Warning Number` | `string` | 10,167 | 99.892% |
| `Date` | `str` | 0 | 0.000% |
| `Product Safety Warning Date` | `str` | 10,167 | 99.892% |
| `Recall Heading` | `str` | 11 | 0.108% |
| `Name of product` | `str` | 539 | 5.296% |
| `Description` | `str` | 418 | 4.107% |
| `Hazard Description` | `str` | 442 | 4.343% |
| `Consumer Action` | `str` | 10,173 | 99.951% |
| `Original Product Safety Warning Announcement` | `str` | 10,167 | 99.892% |
| `Remedy Type` | `str` | 542 | 5.325% |
| `Units` | `str` | 670 | 6.583% |
| `Incidents` | `str` | 668 | 6.563% |
| `Remedy` | `str` | 474 | 4.657% |
| `Sold At Label` | `str` | 1,377 | 13.529% |
| `Sold At` | `str` | 1,350 | 13.264% |
| `Importers` | `str` | 6,762 | 66.437% |
| `Manufacturers` | `str` | 7,196 | 70.702% |
| `Distributors` | `str` | 8,711 | 85.587% |
| `Manufactured In` | `str` | 2,406 | 23.639% |
| `Custom Label` | `str` | 9,704 | 95.343% |
| `Custom Field` | `str` | 9,716 | 95.461% |

#### Date fields

| Column | Parseable dates | Missing/unparseable | Coverage | Range |
|---|---:|---:|---:|---|
| `Date` | 10,178 | 0 | 100.000% | 1973-06-07 to 2026-12-10 |
| `Product Safety Warning Date` | 11 | 10,167 | 0.108% | 2021-04-17 to 2026-03-05 |

#### Category and event/record distributions

**Recall Record Type**
- `Recall only`: 10,164
- `Recall and safety warning`: 11
- `Neither identifier`: 3

**Recall Announcement Year**
- `1973`: 8
- `1974`: 14
- `1975`: 13
- `1976`: 30
- `1977`: 36
- `1978`: 44
- `1979`: 33
- `1980`: 22
- `1981`: 13
- `1982`: 22
- `1983`: 25
- `1984`: 42
- `1985`: 31
- `1986`: 44
- `1987`: 48
- `1988`: 78
- `1989`: 79
- `1990`: 78
- `1991`: 82
- `1992`: 84
- `1993`: 75
- `1994`: 108
- `1995`: 127
- `1996`: 139
- `1997`: 152
- `1998`: 131
- `1999`: 166
- `2000`: 191
- `2001`: 246
- `2002`: 256
- `2003`: 214
- `2004`: 278
- `2005`: 321
- `2006`: 320
- `2007`: 448
- `2008`: 392
- `2009`: 393
- `2010`: 364
- `2011`: 317
- `2012`: 330
- `2013`: 289
- `2014`: 298
- `2015`: 307
- `2016`: 330
- `2017`: 280
- `2018`: 258
- `2019`: 241
- `2020`: 257
- `2021`: 219
- `2022`: 293
- `2023`: 323
- `2024`: 305
- `2025`: 422
- `2026`: 562

**Cpsc Incidents Field Text**
- `Blank`: 668
- `Explicit none/no incident or injury reported`: 2,961
- `Other non-empty source text (not normalized to counts)`: 6,549

The CPSC listing has no structured product-category, model-number, or UPC field. The `Name of product`, `Manufacturers`, `Description`, and `Recall Number` fields are present; model/UPC embedded inside free text are not treated as structured identifiers.

## SaferProducts IncidentReports.csv

### SaferProducts IncidentReports.csv

- Records: 70,000
- Exact duplicate rows: 0
- Unique report numbers: 70000

- Distinct nonblank source product-name values: 64553 (`Product Description`)
- Unique manufacturer values: 10534 (`Manufacturer / Importer / Private Labeler Name`)
- Unique category values: 15 (`Product Category`)
- Product Code values: 701 distinct; maximum distinct `Product Category` values per code: 1. This is a classification code, not an item-level product identifier.
- Model field: `Model Name or Number`; 59,248 non-empty; 57,657 non-placeholder values; 46,614 distinct values after case/whitespace normalization (82.367% of records).
- UPC field: `UPC`; 16,172 non-empty; 10,386 non-placeholder values; 9,362 distinct values after case/whitespace normalization (14.837% of records). After removing at most one leading apostrophe, digit-only 8/12/13/14-character GTIN-shape values: 4,142 records, 3,682 distinct; this is a format check, not a check-digit validation.

| Column | Analysis dtype | Missing | Missing % |
|---|---:|---:|---:|
| `Report No.` | `string` | 0 | 0.000% |
| `Report Date` | `str` | 0 | 0.000% |
| `Sent to Manufacturer / Importer / Private Labeler` | `str` | 697 | 0.996% |
| `Publication Date` | `str` | 0 | 0.000% |
| `Category of Submitter` | `str` | 0 | 0.000% |
| `Product Description` | `str` | 0 | 0.000% |
| `Product Category` | `str` | 0 | 0.000% |
| `Product Sub Category` | `str` | 0 | 0.000% |
| `Product Type` | `str` | 2 | 0.003% |
| `Product Code` | `str` | 0 | 0.000% |
| `Manufacturer / Importer / Private Labeler Name` | `str` | 0 | 0.000% |
| `Brand` | `str` | 1,937 | 2.767% |
| `Model Name or Number` | `string` | 10,748 | 15.354% |
| `Serial Number` | `string` | 31,128 | 44.469% |
| `UPC` | `string` | 53,828 | 76.897% |
| `Date Manufactured` | `str` | 57,016 | 81.451% |
| `Manufacturer Date Code` | `str` | 57,427 | 82.039% |
| `Retailer` | `str` | 13,170 | 18.814% |
| `Retailer State` | `str` | 50,455 | 72.079% |
| `Purchase Date` | `str` | 17,450 | 24.929% |
| `Purchase Date Is Estimate` | `str` | 45,437 | 64.910% |
| `Incident Description` | `str` | 0 | 0.000% |
| `City` | `str` | 5,224 | 7.463% |
| `State` | `str` | 0 | 0.000% |
| `ZIP` | `str` | 5,829 | 8.327% |
| `Location` | `str` | 0 | 0.000% |
| `(Primary) Victim Severity` | `str` | 0 | 0.000% |
| `(Primary) Victim's Sex` | `str` | 0 | 0.000% |
| `My Relation To The (Primary) Victim` | `str` | 48 | 0.069% |
| `(Primary) Victim's Age (years)` | `float64` | 25,818 | 36.883% |
| `Submitter Has Product` | `str` | 12,920 | 18.457% |
| `Product Was Damaged Before Incident` | `str` | 17,582 | 25.117% |
| `Damage Description` | `float64` | 70,000 | 100.000% |
| `Damage Repaired` | `str` | 68,186 | 97.409% |
| `Product Was Modified Before Incident` | `str` | 34,054 | 48.649% |
| `Have You Contacted The Manufacturer` | `str` | 14,781 | 21.116% |
| `If Not Do You Plan To` | `str` | 56,526 | 80.751% |
| `Answer Explanation` | `str` | 37,606 | 53.723% |
| `Company Comments` | `str` | 46,276 | 66.109% |
| `Associated Report Numbers` | `str` | 69,450 | 99.214% |

#### Date fields

| Column | Parseable dates | Missing/unparseable | Coverage | Range |
|---|---:|---:|---:|---|
| `Report Date` | 70,000 | 0 | 100.000% | 2011-03-11 to 2026-11-24 |
| `Sent to Manufacturer / Importer / Private Labeler` | 69,303 | 697 | 99.004% | 2011-07-29 to 2026-11-27 |
| `Publication Date` | 70,000 | 0 | 100.000% | 2011-08-24 to 2026-12-11 |
| `Date Manufactured` | 12,984 | 57,016 | 18.549% | 1900-01-01 to 2026-11-11 |
| `Purchase Date` | 52,550 | 17,450 | 75.071% | 1911-02-12 to 2026-11-20 |

#### Category and event/record distributions

**Product Category**
- `Kitchen`: 24,930
- `Home Maintenance and Structures`: 11,649
- `Furniture, Furnishings & Decorations`: 5,945
- `Electronics`: 5,458
- `Baby`: 5,398
- `Sports and Recreation`: 4,494
- `Toys & Children`: 3,548
- `Yard & Garden`: 3,309
- `Clothing and Accessories`: 1,810
- `Personal Care`: 1,214
- `Containers & Packaging`: 1,137
- `Fuel, Lighters and Fireworks`: 553
- `Hobby`: 421
- `Products at Public Facilities`: 97
- `Drywall`: 37

**Victim Severity**
- `Incident, No Injury`: 40,925
- `Injury, No First Aid or Medical Attention Received`: 6,766
- `Injury, First Aid Received by Non-Medical Professional`: 6,691
- `No Incident, No Injury`: 4,222
- `Injury, Seen by Medical Professional`: 3,877
- `Injury, Emergency Department Treatment Received`: 2,646
- `Injury, Level of care not known`: 1,797
- `Unspecified`: 1,714
- `Injury, Hospital Admission`: 1,014
- `Death`: 348

**Submitter Category**
- `Consumer`: 67,891
- `Public Safety Entity`: 556
- `Local Government Agency`: 430
- `Health Care Professional`: 400
- `State Government Agency`: 354
- `Child Service Provider`: 128
- `Medical Examiner and Coroner`: 128
- `Federal Government Agency`: 112
- `Other`: 1

Model and UPC availability above excludes common explicit placeholder values such as “unknown”, “N/A”, and “I don't know”; the source records themselves were not changed. Non-placeholder model/UPC values have not been independently validated as correct identifiers.
