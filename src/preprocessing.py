"""Clean SaferProducts incident reports for later exploratory analysis."""

from __future__ import annotations

import argparse
import logging
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "raw" / "saferproducts_extracted" / "IncidentReports.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "processed" / "cleaned_incidents.csv"
DEFAULT_REPORT = PROJECT_ROOT / "reports" / "preprocessing_report.md"
LOGGER = logging.getLogger(__name__)

DISCLAIMER_LINES = 1
REPORT_NUMBER = "Report No."
REPORT_DATE = "Report Date"
PUBLICATION_DATE = "Publication Date"
MANUFACTURER_SENT_DATE = "Sent to Manufacturer / Importer / Private Labeler"
MANUFACTURED_DATE = "Date Manufactured"
PURCHASE_DATE = "Purchase Date"
MANUFACTURER = "Manufacturer / Importer / Private Labeler Name"
BRAND = "Brand"
MODEL = "Model Name or Number"
CATEGORY = "Product Category"
PRODUCT_DESCRIPTION = "Product Description"
INCIDENT_DESCRIPTION = "Incident Description"
SEVERITY = "(Primary) Victim Severity"
UPC = "UPC"

DATE_COLUMNS = (
    REPORT_DATE,
    MANUFACTURER_SENT_DATE,
    PUBLICATION_DATE,
    MANUFACTURED_DATE,
    PURCHASE_DATE,
)

PLACEHOLDERS = {
    "",
    "?",
    "??",
    "???",
    "-",
    "unknown",
    "unkown",
    "unk",
    "n/a",
    "na",
    "not applicable",
    "not known",
    "unknown ",
    "unsure",
    "not sure",
    "not available",
    "unavailable",
    "not listed",
    "none",
    "none found",
    "none shown",
    "none visible",
    "none provided",
    "null",
    "[redacted]",
    "redacted",
    "i don't know",
    "i don’t know",
    "i don�t know",
    "i dont know",
    "i do not know",
    "don't know",
    "don’t know",
    "don�t know",
    "dont know",
    "do not know",
    "don't have",
    "don’t have",
    "dont have",
    "do not have",
    "i don't have it",
    "no upc",
    "no upc code",
    "not on product",
    "not provided",
    "not found",
    "cannot find",
    "no longer have",
    "see photo",
    "see photos",
    "see above",
    "no model",
    "no model number",
    "model not known",
    "not provided",
}

FIRE_PATTERN = re.compile(
    r"\bfire(?:s|d)?\b|\bflames?\b|\bburn(?:s|ed|ing)?\b|\bignit(?:e|es|ed|ing|ion)\b",
    flags=re.IGNORECASE,
)
OVERHEATING_PATTERN = re.compile(
    r"\boverheat(?:s|ed|ing)?\b|\btoo hot\b|\bexcessive heat\b",
    flags=re.IGNORECASE,
)
SIZE_ONLY_MODEL_PATTERN = re.compile(r"^(?:size|shape)\s+\S+(?:\s+.*)?$", re.IGNORECASE)

REQUIRED_COLUMNS = (
    REPORT_NUMBER,
    REPORT_DATE,
    PUBLICATION_DATE,
    MANUFACTURER,
    MODEL,
    CATEGORY,
    PRODUCT_DESCRIPTION,
    INCIDENT_DESCRIPTION,
    SEVERITY,
)


def _normalized_text(value: Any) -> str | None:
    """Normalize Unicode, case, and whitespace without rewriting identifiers."""
    if pd.isna(value):
        return pd.NA
    text = unicodedata.normalize("NFKC", str(value))
    text = re.sub(r"\s+", " ", text).strip().casefold()
    if text.strip("'\"") in PLACEHOLDERS or re.fullmatch(r"[?.,-]+", text.strip("'\"")):
        return None
    return text if text else None


def _clean_category(value: Any) -> str | None:
    """Trim category labels and convert explicit placeholders to missing."""
    if pd.isna(value):
        return pd.NA
    text = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(value))).strip()
    if text.casefold() in PLACEHOLDERS or not text:
        return None
    return text


def _validate_columns(frame: pd.DataFrame) -> None:
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Incident report file is missing required columns: {missing}")


def load_incidents(path: Path = DEFAULT_INPUT) -> pd.DataFrame:
    """Load the CP1252 export while skipping its disclaimer preamble."""
    if not path.is_file():
        raise FileNotFoundError(f"Incident report file not found: {path}")
    try:
        frame = pd.read_csv(
            path,
            encoding="cp1252",
            skiprows=DISCLAIMER_LINES,
            dtype="string",
            keep_default_na=False,
            na_values=[""],
            low_memory=False,
        )
    except (OSError, UnicodeError, pd.errors.ParserError) as error:
        raise RuntimeError(f"Could not read incident reports from {path}: {error}") from error
    _validate_columns(frame)
    LOGGER.info("Loaded %s source records from %s", len(frame), path)
    return frame


def _normalize_identity_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Add normalized identity fields while leaving source identifiers untouched."""
    result = frame.copy()
    result["manufacturer_normalized"] = result[MANUFACTURER].map(_normalized_text).astype("string")
    result["brand_normalized"] = result[BRAND].map(_normalized_text).astype("string")
    result["model_normalized"] = result[MODEL].map(_normalized_text).astype("string")
    result["upc_normalized"] = result[UPC].map(_normalized_text).astype("string")
    result["product_category"] = result[CATEGORY].map(_clean_category).astype("string")
    result["injury_severity_normalized"] = (
        result[SEVERITY].map(_normalized_text).astype("string")
    )
    return result


def _parse_dates(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Create separate datetime columns; preserve source date strings."""
    result = frame.copy()
    parse_errors: dict[str, int] = {}
    for source_column in DATE_COLUMNS:
        if source_column not in result.columns:
            continue
        parsed = pd.to_datetime(result[source_column], errors="coerce", format="mixed")
        # Empty values are expected missingness, not parse failures.
        has_source_value = result[source_column].notna() & result[source_column].str.strip().ne("")
        parse_errors[source_column] = int((has_source_value & parsed.isna()).sum())
        feature_name = {
            REPORT_DATE: "report_date",
            MANUFACTURER_SENT_DATE: "sent_to_manufacturer_date",
            PUBLICATION_DATE: "publication_date",
            MANUFACTURED_DATE: "date_manufactured",
            PURCHASE_DATE: "purchase_date",
        }[source_column]
        result[feature_name] = parsed
    return result, parse_errors


def _derive_indicators(frame: pd.DataFrame) -> pd.DataFrame:
    """Add transparent indicators based on explicit severity and narrative text."""
    result = frame.copy()
    severity = result["injury_severity_normalized"]
    is_injury = severity.str.startswith("injury,", na=False)
    is_no_injury = severity.isin(
        ["incident, no injury", "no incident, no injury"]
    )
    is_death = severity.eq("death").fillna(False)
    injury_reported = pd.Series(pd.NA, index=result.index, dtype="boolean")
    injury_reported.loc[is_injury] = True
    injury_reported.loc[is_no_injury] = False
    result["injury_reported"] = injury_reported
    result["death_reported"] = pd.Series(
        pd.array(is_death.where(severity.notna(), pd.NA), dtype="boolean"),
        index=result.index,
    )
    incident_text = result[INCIDENT_DESCRIPTION].astype("string")
    result["fire_related"] = incident_text.str.contains(FIRE_PATTERN, na=pd.NA).astype("boolean")
    result["overheating_related"] = incident_text.str.contains(
        OVERHEATING_PATTERN, na=pd.NA
    ).astype("boolean")
    return result


def _add_identifier_quality(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Flag absent or ambiguous manufacturer/model pairs without merging records."""
    result = frame.copy()
    manufacturer = result["manufacturer_normalized"]
    model = result["model_normalized"]
    unreliable_model = model.map(
        lambda value: bool(SIZE_ONLY_MODEL_PATTERN.fullmatch(value)) if pd.notna(value) else False
    )
    key_available = manufacturer.notna() & model.notna() & ~unreliable_model
    candidate_key = pd.Series(pd.NA, index=result.index, dtype="string")
    candidate_key.loc[key_available] = (
        manufacturer.loc[key_available] + "||" + model.loc[key_available]
    )
    result["product_key_candidate"] = candidate_key

    brand = result["brand_normalized"].fillna("")
    category = result["product_category"].fillna("").map(_normalized_text).fillna("")
    identity_details = pd.DataFrame(
        {"key": candidate_key, "brand": brand, "category": category},
        index=result.index,
    )
    valid_details = identity_details.loc[identity_details["key"].notna()]
    if valid_details.empty:
        ambiguous_keys: set[str] = set()
    else:
        detail_counts = valid_details.groupby("key", dropna=True).agg(
            brands=("brand", lambda values: values[values.ne("")].nunique()),
            categories=("category", lambda values: values[values.ne("")].nunique()),
        )
        ambiguous_keys = set(
            detail_counts.index[
                (detail_counts["brands"] > 1) | (detail_counts["categories"] > 1)
            ].astype(str)
        )

    identifier_status = pd.Series("candidate_only", index=result.index, dtype="string")
    identifier_status.loc[unreliable_model] = "unreliable_model_identifier"
    identifier_status.loc[manufacturer.isna() & model.isna()] = "missing_manufacturer_and_model"
    identifier_status.loc[
        manufacturer.isna() & model.notna() & ~unreliable_model
    ] = "missing_manufacturer"
    identifier_status.loc[manufacturer.notna() & model.isna()] = "missing_model"
    if ambiguous_keys:
        identifier_status.loc[candidate_key.isin(ambiguous_keys)] = "ambiguous_candidate_key"
    result["product_identifier_status"] = identifier_status
    counts = {
        "records_missing_both": int((manufacturer.isna() & model.isna()).sum()),
        "records_missing_manufacturer": int(manufacturer.isna().sum()),
        "records_missing_model": int(model.isna().sum()),
        "records_with_candidate_key": int(candidate_key.notna().sum()),
        "records_unreliable_model_identifier": int(
            identifier_status.eq("unreliable_model_identifier").sum()
        ),
        "records_candidate_only": int(identifier_status.eq("candidate_only").sum()),
        "records_ambiguous_candidate_key": int(
            identifier_status.eq("ambiguous_candidate_key").sum()
        ),
        "distinct_candidate_keys": int(candidate_key.nunique(dropna=True)),
        "ambiguous_candidate_key_count": len(ambiguous_keys),
    }
    return result, counts


def clean_incidents(
    source: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean records and derive features while retaining all nonduplicate source rows."""
    _validate_columns(source)
    source_count = len(source)
    duplicate_mask = source.duplicated(keep="first")
    duplicate_count = int(duplicate_mask.sum())
    cleaned = source.loc[~duplicate_mask].copy().reset_index(drop=True)
    cleaned = _normalize_identity_columns(cleaned)
    cleaned, date_parse_errors = _parse_dates(cleaned)
    cleaned = _derive_indicators(cleaned)
    cleaned, identifier_quality = _add_identifier_quality(cleaned)

    if len(cleaned) != source_count - duplicate_count:
        raise RuntimeError("Internal row-count validation failed during cleaning.")

    report: dict[str, Any] = {
        "source_records": source_count,
        "exact_duplicates_removed": duplicate_count,
        "records_retained": len(cleaned),
        "records_removed": duplicate_count,
        "date_parse_errors": date_parse_errors,
        "identifier_quality": identifier_quality,
        "cleaned_missing": {
            str(column): {
                "count": int(cleaned[column].isna().sum()),
                "percent": round(cleaned[column].isna().mean() * 100, 3),
            }
            for column in cleaned.columns
        },
        "cleaned_duplicate_rows": int(cleaned.duplicated().sum()),
    }
    return cleaned, report


def _date_range(series: pd.Series) -> tuple[str | None, str | None]:
    valid = series.dropna()
    if valid.empty:
        return None, None
    return str(valid.min())[:10], str(valid.max())[:10]


def _true_count(series: pd.Series) -> int:
    """Count true nullable-boolean feature values without treating missing as false."""
    return int(np.count_nonzero(series.eq(True).fillna(False).to_numpy()))


def write_preprocessing_report(
    report_path: Path,
    cleaned: pd.DataFrame,
    metrics: dict[str, Any],
    input_path: Path,
    output_path: Path,
) -> None:
    """Write observed cleaning and validation results."""
    identifier = metrics["identifier_quality"]
    lines = [
        "# Preprocessing Report",
        "",
        "## Scope",
        "",
        "This step cleans SaferProducts incident reports only. It does not train a model, merge records, or use CPSC recalls as verified product labels. Original product and incident description text, original manufacturer/model/UPC fields, and source date strings are retained. Cleaned dates and normalized identifiers are stored in separate feature columns.",
        "",
        f"- Input: `{input_path}` (CP1252; one leading disclaimer line skipped).",
        f"- Output: `{output_path}`.",
        "",
        "## Record accounting",
        "",
        f"- Source records loaded: {metrics['source_records']:,}.",
        f"- Exact duplicate rows removed (keeping first copy): {metrics['exact_duplicates_removed']:,}.",
        f"- Records retained: {metrics['records_retained']:,}.",
        f"- Records removed: {metrics['records_removed']:,}.",
        f"- Retention check: {metrics['records_retained']:,} retained + {metrics['records_removed']:,} removed = {metrics['source_records']:,} loaded.",
        f"- Duplicate rows after cleaning: {metrics['cleaned_duplicate_rows']:,}.",
        "",
        "No other records were dropped or imputed. Blank cells remain missing; placeholder handling is applied only to added normalized identity/category/severity fields. Original source values remain available alongside normalized columns.",
        "",
        "## Transformations and features",
        "",
        "- Manufacturer, brand, model, and UPC normalized features use Unicode NFKC, lowercase/casefold, and collapsed whitespace. Common explicit placeholders (including blank, Unknown, N/A, and variants) become missing in normalized fields. Original fields are preserved; punctuation, leading zeros, and source spelling are not modified in those fields.",
        "- Added `product_category` (trimmed source category), `manufacturer_normalized`, `brand_normalized`, `model_normalized`, `upc_normalized`, `injury_severity_normalized`, and `product_key_candidate` (normalized manufacturer + model, only when both are present). Candidate keys are not verified identities and were not used to merge rows.",
        "- Source date strings are preserved. Added `report_date`, `publication_date`, `sent_to_manufacturer_date`, `date_manufactured`, and `purchase_date` as separate datetime features in memory. In the CSV they are serialized as ISO `YYYY-MM-DD` values (blank when missing), so reload them with `pandas.to_datetime`. Report and publication dates remain distinct.",
        "- Added nullable `injury_reported` and `death_reported` based on explicit `(Primary) Victim Severity` values. Unknown/unmapped severity remains missing rather than being treated as no injury.",
        "- Added `fire_related` and `overheating_related` as transparent keyword indicators over `Incident Description`. They are text-derived triage signals, not validated hazard labels or proof a product is defective.",
        "",
        "## Identifier quality",
        "",
        f"- Records missing both normalized manufacturer and model: {identifier['records_missing_both']:,}.",
        f"- Records missing manufacturer: {identifier['records_missing_manufacturer']:,}.",
        f"- Records missing model: {identifier['records_missing_model']:,}.",
        f"- Records with an unreliable size/shape-only model value: {identifier['records_unreliable_model_identifier']:,}.",
        f"- Records with a nonmissing candidate key: {identifier['records_with_candidate_key']:,}.",
        f"- Distinct manufacturer+model candidate keys: {identifier['distinct_candidate_keys']:,}.",
        f"- Candidate keys ambiguous across multiple nonblank brands or categories: {identifier['ambiguous_candidate_key_count']:,} ({identifier['records_ambiguous_candidate_key']:,} records flagged).",
        "",
        "Manufacturer + model is not a guaranteed unique product identifier. Repeated keys are retained as separate incident reports; candidate keys with multiple brands/categories are flagged for review, and remaining candidate keys must not be interpreted as verified product identities.",
        "",
        "## Date validation",
        "",
        "| Source field | Parsed feature | Parse failures among nonblank source values | Missing parsed dates | Parsed range |",
        "|---|---|---:|---:|---|",
    ]
    for source_column, feature_column in (
        (REPORT_DATE, "report_date"),
        (PUBLICATION_DATE, "publication_date"),
        (MANUFACTURER_SENT_DATE, "sent_to_manufacturer_date"),
        (MANUFACTURED_DATE, "date_manufactured"),
        (PURCHASE_DATE, "purchase_date"),
    ):
        if feature_column not in cleaned.columns:
            continue
        start, end = _date_range(cleaned[feature_column])
        lines.append(
            f"| `{source_column}` | `{feature_column}` | "
            f"{metrics['date_parse_errors'].get(source_column, 0):,} | "
            f"{cleaned[feature_column].isna().sum():,} | {start} to {end} |"
        )
    lines.extend([
        "",
        "## Feature and post-cleaning validation",
        "",
        f"- Category values present: {cleaned['product_category'].nunique(dropna=True):,}.",
        f"- Injury reported true/false/missing: {_true_count(cleaned['injury_reported']):,} / "
        f"{int(cleaned['injury_reported'].eq(False).sum()):,} / {int(cleaned['injury_reported'].isna().sum()):,}.",
        f"- Death reported true/false/missing: {_true_count(cleaned['death_reported']):,} / "
        f"{int(cleaned['death_reported'].eq(False).sum()):,} / {int(cleaned['death_reported'].isna().sum()):,}.",
        f"- Fire-related keyword indicator true/false/missing: {_true_count(cleaned['fire_related']):,} / "
        f"{int(cleaned['fire_related'].eq(False).sum()):,} / {int(cleaned['fire_related'].isna().sum()):,}.",
        f"- Overheating-related keyword indicator true/false/missing: {_true_count(cleaned['overheating_related']):,} / "
        f"{int(cleaned['overheating_related'].eq(False).sum()):,} / {int(cleaned['overheating_related'].isna().sum()):,}.",
        f"- Missing values after cleaning: {sum(item['count'] for item in metrics['cleaned_missing'].values()):,} across all retained source and derived columns; missingness is preserved rather than imputed.",
        "",
        "| Column | Missing after cleaning | Missing % |",
        "|---|---:|---:|",
    ])
    for column, missing in metrics["cleaned_missing"].items():
        lines.append(f"| `{column}` | {missing['count']:,} | {missing['percent']:.3f}% |")
    lines.extend([
        "",
        "## Readiness",
        "",
        "The output is ready for exploratory data analysis of complaint timing, category, severity, and text-derived signals, with the identifier and temporal caveats above. It is not a verified product-level training set and does not establish that any complaint proves a defect.",
    ])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def preprocess(
    input_path: Path = DEFAULT_INPUT,
    output_path: Path = DEFAULT_OUTPUT,
    report_path: Path = DEFAULT_REPORT,
    *,
    force: bool = False,
) -> dict[str, Any]:
    """Load, clean, validate, and save incidents and a Markdown report."""
    if output_path.exists() and not force:
        raise FileExistsError(
            f"Output already exists: {output_path}. Pass --force to replace it."
        )
    source = load_incidents(input_path)
    cleaned, metrics = clean_incidents(source)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        cleaned.to_csv(output_path, index=False, encoding="utf-8")
        write_preprocessing_report(report_path, cleaned, metrics, input_path, output_path)
    except (OSError, ValueError) as error:
        raise RuntimeError(f"Could not save preprocessing outputs: {error}") from error
    LOGGER.info(
        "Preprocessing complete: retained %d of %d records; removed %d exact duplicates.",
        metrics["records_retained"],
        metrics["source_records"],
        metrics["records_removed"],
    )
    return metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument(
        "--force", action="store_true", help="Replace an existing cleaned output file."
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        preprocess(args.input, args.output, args.report, force=args.force)
    except (FileNotFoundError, FileExistsError, ValueError, RuntimeError) as error:
        LOGGER.error("%s", error)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
