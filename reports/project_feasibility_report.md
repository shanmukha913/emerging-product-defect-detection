# Project Feasibility Report

> Superseded by [updated_feasibility_report.md](updated_feasibility_report.md), which analyzes the local `data/raw/SPDB.zip` export. The earlier metrics below were generated before that archive was available.

## 1. Dataset sources and access

- CPSC recalls: [official recalls portal](https://www.cpsc.gov/Recalls), which links the all-recalls CSV at `https://www.cpsc.gov/s3fs-public/recall-data/recalls_recall_listing.csv`.
- SaferProducts: [official public search](https://www.saferproducts.gov/PublicSearch), with a public database ZIP at `https://www.saferproducts.gov/SPDB.zip`.
- CPSC NEISS: [official NEISS data page](https://www.cpsc.gov/Research--Statistics/NEISS-Injury-Data); annual downloadable Excel, tab-delimited, or SAS files, generally covering the most recent 20 years.

## 2. Download and authentication

These are public file downloads; no API key or application key is required. No official, currently working SaferProducts incident API endpoint or API key documentation was verified; the older REST URL tested returned HTTP 404. No documented rate limit was found for these static file downloads. The CPSC portal says data updates weekly. If the SaferProducts ZIP returns HTTP 403 to the collector, open [SaferProducts Public Search](https://www.saferproducts.gov/PublicSearch), click **Public Database Export**, and save the downloaded ZIP as `data/raw/saferproducts_public_export.zip`; then rerun the analysis command. This is the same official export, not a substitute dataset.

Observed in this setup: CPSC CSV collection succeeded; automated SaferProducts ZIP collection returned HTTP 403. The SaferProducts report metrics below remain unmeasured until its official export is saved locally.

Commands: `python -m src.data_collection.collect_cpsc_recalls` and `python -m src.data_collection.collect_saferproducts_reports`. Existing outputs are not overwritten unless `--force` is explicitly supplied.

## 3. Dataset sizes and date coverage

- CPSC recall listing: 10,178 rows; observed date field `Date` range 1973-06-07 to 2026-12-10.
- SaferProducts incidents: not locally available, so size and coverage were not measured.
- The CPSC recalls portal states that full recall data go back to 1973. The dataset’s actual first/last parsed dates are measured above, not inferred.
- The SaferProducts export is a snapshot of publicly published reports; its precise start/end coverage must be taken from observed record dates, and may differ from dates on the underlying incidents.

## 4. Data quality findings

See [data_quality_report.md](data_quality_report.md) for measured columns, dtypes, missingness, exact duplicate counts, date ranges, and available unique product/manufacturer/category counts.

## 5. Product matching feasibility

- Not measured because one or both official source files are unavailable locally.

Exact normalized field values are not proof that two records refer to the same physical product. Recall descriptions may contain several products or model ranges, and incident records can have missing, inconsistent, or free-text identifiers.

## 6. Prediction target feasibility

- Incident-date availability, semantics, and reliability must be verified against the actual export and its disclaimer. Distinguish event occurrence, report submission, and publication timestamps if the source supplies them; completeness was not measured in this run.
- CPSC recall announcement dates are available in the listing (`Date`); recall timing is therefore observable at announcement level.
- A product-level history can only be reconstructed for records with stable identifiers and dates. Product names/manufacturer text are not reliable unique keys by themselves.
- Count positive examples from eligible, uniquely matched products and use time-based splits only after resolving report-date semantics and duplicates. Do not infer sufficient positives from raw recall counts.
- A product with no observed recall is unlabeled, not confirmed safe. Treating every non-recalled product as a negative creates outcome misclassification and selection bias.
- Avoid leakage by using only reports whose availability timestamp is at or before each prediction cutoff; exclude recall announcement, post-recall reports, and later-updated fields. A retrospective export may not preserve when a report first became public.
- A 90-day forecast needs mature follow-up windows and chronological splits that leave 90 days after each cutoff; recent cutoffs are censored.
- The downloaded CPSC file has 10,175 rows with a recall number; this is a count of source records, not verified product-level positive examples.
- Incident-date availability/reliability, report date semantics, incident distributions, and incident-side missingness were not empirically measured because the SaferProducts export is not local.
- Product-level complaint histories, eligible positive counts after matching, and chronological train/validation/test sample sizes remain unmeasured. The CPSC date span supports chronological partitioning in principle, but does not establish sufficient linked product-level data.

A more defensible initial framing is ranking/escalation of unusual complaint signals for human review, without calling the score a recall probability. For supervised evaluation, a narrow target such as 'observed CPSC recall announcement within 90 days among products with verified identifiers and adequate observation windows' is possible, but remains subject to reporting and matching bias. Unlabeled or positive-unlabeled methods may be explored only after label and observation processes are characterized.

## 7. Major limitations and risks

- No stable universal product identifier is guaranteed across these sources; UPC/model coverage must be measured.
- Consumer incident reports are self-selected and are not an exposure-adjusted measure of defect prevalence; review/publication processes may affect what appears in the public export.
- Recalls can follow investigations and negotiations; timing and public-report availability are not equivalent to onset of a defect.
- CPSC recall CSV content may include product safety warnings and text fields with HTML entities; keep source bytes intact and normalize only in derived analyses.
- NEISS is a probability-sample emergency-department injury surveillance dataset, not a complaint database or product-recall linkage source. Its focus is injury estimates and case narratives rather than product-model identity; useful only as optional product-category injury context, not as the main target source.

## 8. Recommended next steps

1. Run both collectors and archive dated source snapshots; use `--force` only when intentionally replacing a snapshot.
2. Review the measured date columns and official export disclaimer; establish which timestamps reflect incident occurrence, report submission, publication, and recall announcement.
3. Manually validate a sample of identifier-based links before considering any product matching as ground truth.
4. Define product eligibility, observation windows, and censoring rules; quantify positive counts only after conservative matching.
5. Keep non-recalled products unlabeled unless an independently defensible negative cohort is available.
6. Consider NEISS only for category-level context after reviewing its data dictionary and sampling weights.

## 9. Recommendation

**CONDITIONAL GO** for data collection, data-quality work, and a human-reviewed complaint-signal early-warning prototype. **Not yet a GO** for a validated 90-day recall prediction model: that depends on verified incident/report timestamps, adequate exact product linkage, positive-example counts, and a defensible treatment of unlabeled products. No model or dashboard is built in this phase.
