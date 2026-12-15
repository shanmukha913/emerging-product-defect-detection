# Updated Feasibility Report

## 1. Actual dataset sizes

- CPSC CSV: **10,178 total rows**, including 10,175 rows with a recall number representing 10,151 distinct recall IDs; exact duplicate rows: 7.
- SaferProducts IncidentReports.csv: **70,000 report records**; exact duplicate rows: 0.
- SaferProducts archive: `data/raw/SPDB.zip` (39,266,826 bytes); extracted to `data/raw/saferproducts_extracted/`.

## 2. SPDB.zip extracted files

- `Disclaimer.txt` — 262 bytes, utf-8 text encoding.
- `IncidentReports.csv` — 99,669,435 bytes, cp1252 text encoding.
- `Recalls.csv` — 10,088,594 bytes, cp1252 text encoding.
- `IncidentReports.csv` is the incident-report dataset. `Disclaimer.txt` is supporting documentation. `Recalls.csv` contains supporting repair and recall sections, not the consumer incident-report table.

## 3. Data quality findings

- CPSC product names: 9,123; manufacturers: 2,570. No structured CPSC product category, model number, or UPC column is available.
- SaferProducts product descriptions: 64,553; manufacturers: 10,534; categories: 15.
- SaferProducts model values: 57,657 non-placeholder records (82.37%), 46,614 distinct after normalization. UPC values: 10,386 non-placeholder records (14.84%), 9,362 distinct after normalization; 4,142 records (3,682 distinct) have only digits in common UPC/GTIN lengths after removing at most one leading apostrophe; format/check-digit validity is not otherwise verified.
- SaferProducts has 701 distinct `Product Code` values, with at most 1 `Product Category` value(s) per code; this is a category code, not an item-level identifier.
- Full fields, dtypes, per-column missing counts/percentages, category/severity distributions, and date ranges are in [data_quality_report.md](data_quality_report.md).

## 4. Product matching results

- Exact structured identifier-linked incident records: 0 (0.0000%).
- Exact structured identifier-linked CPSC records: 0 (0.0000%).
- Distinct recall IDs among exact links: 0.
- Product-name + manufacturer candidate incident records for manual review: 0 (0.0000%), from 0 candidate pairs.
- Ambiguous candidate incident records: 0; unmatched incident records: 70,000.
- No approximate matching was used. Exact text matches remain candidates because CPSC names and SaferProducts product descriptions may use different scopes and do not provide common stable product IDs.

See [product_matching_report.md](product_matching_report.md) for match percentages, ambiguity counts, field availability, and examples.

## 5. Temporal data limitations

- SaferProducts structured `Report Date`: 70,000 records; 2011-03-11 to 2026-11-24.
- SaferProducts `Publication Date`: 70,000 records; 2011-08-24 to 2026-12-11.
- SaferProducts `Sent to Manufacturer / Importer / Private Labeler` is also present; 69,303 parseable values. `Purchase Date` is not an incident date.
- Among 70,000 records with both Report Date and Publication Date, the median report-to-publication lag is 25.0 days (range 14 to 2127; 0 have publication before report date). These fields mark different workflow events.
- No structured field explicitly labeled `Incident Date` was found. Report Date, send-to-company date, publication date, and purchase date represent different events; Report Date is not proof of when a harmful event occurred.
- Monthly counts are calculable by the available Report Date/Publication Date fields; Publication Date spans 185 calendar months. A product-month table can be grouped by non-placeholder model + manufacturer: 55,965 model/manufacturer/month groups in this snapshot.
- Structured victim severity and product category are present. Incident narratives are available in `Incident Description` for 70,000 records; simple whole-word text mentions (not validated hazard labels): fire=17,095, overheating=2,077, smoke=7,727.
- Candidate-link date check: 0 candidate pairs have Report Date before a recall date; 0 have Publication Date before it. These are unverified-name-match counts, not validated early-warning examples.
- The export is a point-in-time snapshot. It has no history of report edits or publication-state changes; do not assume a retrospective Publication Date alone proves what was visible or unchanged at each historical cutoff. Text such as company comments and later-added fields could leak future information.

## 6. Eligible positive example count

- Verified product-level positive examples under the available exact structured matching fields: **0 distinct recall IDs** linked to incident reports. This is the number identified by the strict linkage procedure, not a claim that no real recalled products have complaints.
- CPSC recall IDs with records in the source are not eligible supervised positives unless a product-level link and pre-cutoff report availability can be established. Candidate-only text links are not counted as verified positives.

## 7. Is the 90-day task defensible?

- Monthly incident counts can be computed, and both report and publication dates exist. A descriptive product-month dataset is technically constructible using SaferProducts model/manufacturer fields, subject to identifier noise and date semantics.
- The intended target—whether the corresponding product receives a CPSC recall announcement within 90 days—is **not currently defensible for supervised evaluation**: zero exact cross-source product links are identified because CPSC lacks structured UPC/model/product IDs, and a retrospective export does not guarantee historical feature availability.
- Historical recall frequency by product category cannot be joined directly: the CPSC listing has no structured product category, while SaferProducts `Product Code` is a category classification and is not shared as an item identifier.
- Negative labels are not available by default: a product without a recorded recall is unlabeled, not confirmed safe. Positive-unlabeled methods do not fix absent cross-source identity or publication-time leakage.

## 8. Recommended ML approach

- Next phase: do not train a recall-probability classifier yet. The strict candidate rule found no exact-text product-name + manufacturer links; investigate official CPSC recall notices and source-specific product descriptions to build a documented, human-reviewed linkage table. Do not treat text similarity as confirmed identity.
- If supervised labeling later becomes defensible, begin with a small interpretable traditional model and time-based evaluation, using only reports published by each cutoff and a fully observed 90-day outcome window. Treat non-recalled products as unlabeled or use a justified comparison cohort.
- In parallel, a retrospective anomaly-detection / triage analysis within SaferProducts alone can examine unusual monthly report counts by model + manufacturer and category (for example robust historical-count baselines); present it as a review signal rather than safety/recall probability and audit identifier quality, category mix, and volume effects.
- A practical next phase is to build a reviewed cross-source linkage table using evidence from official CPSC recall notices, then construct monthly features using Publication Date as a conservative availability cutoff. Keep this linkage work separate from automated fuzzy scoring.

## 9. Remaining limitations

- Self-selected public reports are not exposure-adjusted and do not represent all product usage or defects.
- Manufacturer naming, free-text descriptions, and user-entered UPC/model values contain variability and placeholders.
- Candidate-only exact-text links may be broad/ambiguous; manually validate before labels are created.
- No event date field is supplied, so Report Date can be later than occurrence; no historical dataset snapshots or record-change log are available here.
- Injury severity/category are structured, while fire/overheating indicators would need validated text-derived rules. Description keyword mentions are not confirmed hazard labels.

## 10. Recommendation

**CONDITIONAL GO** for data preparation, manual product-link validation, and within-source anomaly triage. **NO-GO for training or claiming a validated 90-day product recall prediction model at this stage**, until sufficiently reliable cross-source identifiers, historical availability timestamps, and a defensible positive/unlabeled evaluation design are established.

Original ZIP preserved at `C:\Users\Windows\Downloads\Supplychain\emerging-product-defect\data\raw\SPDB.zip`; extracted data remain under `C:\Users\Windows\Downloads\Supplychain\emerging-product-defect\data\raw\saferproducts_extracted`.
