# Emerging Product Defect Detection and Early Warning System

Current phase: official source data discovery, local archive extraction, data-quality analysis, product matching, and feasibility assessment. This phase intentionally does not train a model or build a dashboard.

## Project layout

```text
data/
  raw/                 Original source downloads (ignored by Git)
  processed/           Derived local data (ignored by Git)
notebooks/
reports/
src/
  analysis/
  data_collection/
  data_processing/
tests/
```

## Verified sources

| Source | Official access | Format and observed fields | Authentication / limits |
|---|---|---|---|
| CPSC recalls | [Recalls & Product Safety Warnings](https://www.cpsc.gov/Recalls) links the [all-recalls CSV](https://www.cpsc.gov/s3fs-public/recall-data/recalls_recall_listing.csv). | A single downloadable CSV, so pagination does not apply. The official listing includes recall number, warning number, date, heading, product name, description, hazard, consumer action, remedy, units, incidents, sales, importers, manufacturers, distributors, and manufactured-in fields. The portal states the full recall dataset extends back to 1973 and updates weekly. The downloaded file is the authoritative source for actual field names and observed date coverage. | The downloadable CSV is public and requires no API key. The official recalls page documents no request quota/rate limit for the static download. No separate current CPSC recall API was verified for this workflow. |
| SaferProducts.gov public incident reports | [Public Search](https://www.saferproducts.gov/PublicSearch) links a [public database export ZIP](https://www.saferproducts.gov/SPDB.zip). | The inspected ZIP contains `IncidentReports.csv`, `Recalls.csv`, and `Disclaimer.txt`; pagination does not apply. The incident CSV uses Windows-1252 encoding and starts with a disclaimer line before its header. Actual fields/date coverage are measured from the local snapshot. | The public export is available without an application/API key. The legacy URL probed, `https://www.saferproducts.gov/RestWebServices/IncidentManagement.svc/Incident?format=json`, returned HTTP 404; no official current API documentation or key requirement was verified. No rate limit for the static export was found in the official public-search material. The export is limited to reports publicly released in the public database; it is not every submitted report. |
| NEISS (supplementary only) | [Official NEISS data page](https://www.cpsc.gov/Research--Statistics/NEISS-Injury-Data) and [Access NEISS](https://www.cpsc.gov/cgibin/NEISSQuery/home.aspx). | Archived annual data can be downloaded as Excel, tab-delimited, or SAS files; data dictionary and annual highlights are available. The CPSC says the most recent 20 years are available online, with the latest calendar year generally available in April. | Public query/download workflow; no API key was identified on the official access page. NEISS is a hospital emergency-department injury surveillance sample and does not provide complaint-level or reliable product-model links; it is not used by the collectors or primary prediction label. |

SaferProducts reports may include review/redaction and publication processes. Read the `Disclaimer.txt` distributed inside each ZIP before interpreting incident fields. Public reports are not a representative sample of all product use or failures.

## Setup and run

Python 3.10+ is recommended. From this folder:

```powershell
python -m pip install -r requirements.txt
python -m src.data_collection.extract_saferproducts_archive
python -m src.analysis.analyze_local_data
python -m pytest
```

The optional CPSC collector preserves downloaded response bytes, retries transient HTTP errors and rate limiting, validates the response, and refuses to replace an existing file unless `--force` is provided. No API credentials are required for the official bulk sources.

The current local SaferProducts archive is `data/raw/SPDB.zip`. Preserve that original filename and archive. The commands above safely extract it and analyze both local sources.

Extraction refuses an existing destination, validates ZIP contents and paths, and extracts to `data/raw/saferproducts_extracted/`. Analysis verifies extracted bytes against the original archive. It reads the `IncidentReports.csv` after its leading disclaimer row and reports the companion `Recalls.csv` sections. Reports written:

- `reports/data_quality_report.md`
- `reports/product_matching_report.md`
- `reports/updated_feasibility_report.md`

The previous `reports/project_feasibility_report.md` is an earlier pre-download assessment; use `updated_feasibility_report.md` for current results from the local `SPDB.zip`.

## Step 2: exploratory data analysis

After preprocessing, run:

```powershell
python -m src.eda
```

The analysis reads `data/processed/cleaned_incidents.csv` without modifying it, reads limitations from `reports/preprocessing_report.md`, saves `reports/eda_report.md`, and generates figures under `reports/figures/`. Plotting uses Matplotlib and Seaborn.

## Step 3: feature engineering

After EDA, create monthly complaint-count features and scaled clustering inputs:

```powershell
python -m src.feature_engineering
```

This writes product-month and category-month datasets, product-candidate and category clustering features, and `reports/feature_engineering_report.md`. Product groups are normalized manufacturer+model candidates, not verified product identities. Monthly predictors use Publication Date as a retrospective availability cutoff; early incomplete history remains missing. The product-month CSV is large (about 575 MB for the current export). Existing outputs are not overwritten unless `--overwrite` is supplied. This step prepares data only; it does not train models.

## Step 4: exploratory model development

After reviewing the feature-engineering report, run:

```powershell
python -m src.model_development
```

This evaluates category-level next-month report-count regression with chronological train/validation/test periods and naive count baselines, then compares product-candidate K-Means values on repeated-report groups. Single-report groups remain in the assignment output with an explicit not-clustered status. Models, cluster assignments, evaluation tables, plots, and `reports/model_development_report.md` are saved separately. It does not predict recalls or confirmed defects. Existing outputs are protected; use `--overwrite` only when intentionally replacing all model-development artifacts.

### Gradient Boosting comparison

To compare a separately saved Gradient Boosting model against the existing Random Forest and rolling-average baselines on the same chronological test rows, run:

```powershell
python -m src.gradient_boosting
```

The experiment tunes only by validation MAE, refits on train+validation, and writes new files under `models/regression/`, `reports/`, and `reports/figures/`. It reads but never overwrites the Random Forest model or existing Step 4 reports. Use `--overwrite` only to replace Gradient Boosting outputs created by this experiment.

### K-Means cluster interpretation

To summarize the existing saved K=2 product-candidate clusters without fitting or changing a model, run:

```powershell
python -m src.interpret_clusters
```

This verifies assignment-to-feature matches and writes `reports/cluster_interpretation_report.md` plus simple figures under `reports/figures/`. It refuses to overwrite existing interpretation outputs.

## Step 6: simple category early warning

To flag category-month report counts above a rolling historical threshold, run:

```powershell
python -m src.early_warning
```

The mechanism uses Report Date months and Publication Date as an as-of proxy, requires six observed and complete prior category-months, leaves missing category-months unfilled, and marks partial boundary months as not evaluated. It creates a results CSV, report, and figures without fitting an additional ML algorithm or overwriting prior outputs. If regenerating these specific outputs, pass `--overwrite`; earlier model artifacts and reports are not affected.

## Step 7: Streamlit dashboard

Install the listed dependencies if needed, then from the project root run:

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The dashboard reads the existing cleaned incidents, K-Means assignments/profiles, Gradient Boosting comparison/report/plot, and early-warning results. It does not retrain or modify models or prior outputs. Missing files or required columns are reported in the relevant section. Complaint reports and alerts are exploratory signals only, not verified defects, safety findings, or recall predictions.

## Step 1: incident preprocessing

After extraction, clean the SaferProducts incident CSV without changing the raw inputs:

```powershell
python -m src.preprocessing
```

This writes `data/processed/cleaned_incidents.csv` and `reports/preprocessing_report.md`. Existing cleaned output is not overwritten by default; pass `--force` only when intentionally regenerating it. Original source columns and text are retained, dates and normalized identifiers are added separately, and no records are merged. Run preprocessing tests with:

```powershell
python -m pytest -q tests\test_preprocessing.py
```

## Current phase boundary

No database is introduced. The dashboard reuses saved project outputs and performs no model training. Data matching uses exact normalized field values only, with conservative evidence requirements; exact text overlap is still not proof of product identity. Products without observed recalls remain unlabeled rather than being presumed safe.
