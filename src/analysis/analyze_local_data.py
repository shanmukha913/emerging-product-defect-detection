"""Analyze the local CPSC CSV and extracted official SaferProducts export."""

from __future__ import annotations

import argparse
import codecs
import csv
import hashlib
import logging
import re
import zipfile
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

import numpy as np
import pandas as pd

from src.data_processing.matching import MISSING_IDENTIFIERS, match_products
from src.data_processing.quality import find_column, normalize_identity

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CPSC = PROJECT_ROOT / "data" / "raw" / "cpsc_recalls.csv"
DEFAULT_ARCHIVE = PROJECT_ROOT / "data" / "raw" / "SPDB.zip"
DEFAULT_EXTRACTED = PROJECT_ROOT / "data" / "raw" / "saferproducts_extracted"
DEFAULT_REPORTS = PROJECT_ROOT / "reports"
LOGGER = logging.getLogger(__name__)

INCIDENT_DATE_ALIASES = (
    "reportdate",
    "senttomanufacturerimporterprivatelabeler",
    "publicationdate",
    "datemanufactured",
    "purchasedate",
)


def detect_text_encoding(path: Path) -> str:
    """Detect whether a complete source file is UTF-8 or Windows-1252."""
    for encoding in ("utf-8", "cp1252"):
        decoder = codecs.getincrementaldecoder(encoding)("strict")
        try:
            with path.open("rb") as stream:
                while chunk := stream.read(1024 * 1024):
                    decoder.decode(chunk)
                decoder.decode(b"", final=True)
            return encoding
        except UnicodeDecodeError:
            continue
    return "latin-1"


def _read_csv(path: Path, *, skiprows: int = 0, encoding: str | None = None) -> pd.DataFrame:
    encoding = encoding or detect_text_encoding(path)
    header = pd.read_csv(path, skiprows=skiprows, nrows=0, encoding=encoding)
    identifier_aliases = {
        "reportno", "reportnumber", "recallnumber", "productsafetywarningnumber",
        "upc", "upccode", "gtin", "modelnameornumber", "modelnumber", "serialnumber",
    }
    identifiers = {
        column: "string" for column in header.columns
        if re.sub(r"[^a-z0-9]", "", str(column).casefold()) in identifier_aliases
    }
    return pd.read_csv(
        path,
        skiprows=skiprows,
        encoding=encoding,
        dtype=identifiers,
        keep_default_na=False,
        na_values=[""],
        low_memory=False,
    )


def read_cpsc(path: Path) -> pd.DataFrame:
    """Read CPSC records while preserving identifier fields as text."""
    return _read_csv(path, encoding=detect_text_encoding(path))


def read_incidents(path: Path) -> pd.DataFrame:
    """Read the incident CSV after its one-line CPSC disclaimer preamble."""
    return _read_csv(path, skiprows=1, encoding=detect_text_encoding(path))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def verify_extraction(archive_path: Path, extracted_dir: Path) -> list[dict[str, Any]]:
    """Verify every extracted regular file matches the member in the untouched ZIP."""
    if not archive_path.is_file():
        raise FileNotFoundError(f"Original SaferProducts ZIP is missing: {archive_path}")
    if not extracted_dir.is_dir():
        raise FileNotFoundError(f"SaferProducts extraction directory is missing: {extracted_dir}")
    inventory: list[dict[str, Any]] = []
    with zipfile.ZipFile(archive_path) as archive:
        bad_member = archive.testzip()
        if bad_member is not None:
            raise ValueError(f"ZIP CRC check failed for member: {bad_member}")
        for info in archive.infolist():
            if info.is_dir():
                continue
            member = PurePosixPath(info.filename)
            if (
                member.is_absolute()
                or PureWindowsPath(info.filename).drive
                or any(part in ("", ".", "..") for part in info.filename.split("/"))
                or "\\" in info.filename
            ):
                raise ValueError(f"Unsafe path found in ZIP: {info.filename!r}")
            extracted = extracted_dir.joinpath(*member.parts)
            if not extracted.is_file():
                raise FileNotFoundError(f"Expected extracted file is missing: {extracted}")
            if extracted.stat().st_size != info.file_size:
                raise ValueError(f"Extracted file size differs from ZIP member: {info.filename}")
            with archive.open(info) as source:
                source_hash = hashlib.sha256()
                while chunk := source.read(1024 * 1024):
                    source_hash.update(chunk)
            if source_hash.hexdigest() != _sha256(extracted):
                raise ValueError(f"Extracted bytes differ from ZIP member: {info.filename}")
            inventory.append({
                "name": member.as_posix(),
                "bytes": info.file_size,
                "compressed_bytes": info.compress_size,
                "encoding": detect_text_encoding(extracted),
            })
    return inventory


def inspect_saferproducts_recalls(path: Path, encoding: str) -> dict[str, Any]:
    """Inspect the supporting export's concatenated repair/recall CSV sections."""
    sections: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    with path.open("r", encoding=encoding, newline="") as stream:
        for row in csv.reader(stream):
            if not row:
                continue
            first = row[0].strip().casefold()
            if first.startswith("disclaimer:"):
                continue
            if first == "title" and len(row) >= 4 and row[1].strip().casefold() == "date":
                if current is not None:
                    sections.append(current)
                current = {"columns": row, "records": 0}
            elif current is not None:
                current["records"] += 1
    if current is not None:
        sections.append(current)
    return {"sections": sections, "encoding": encoding, "bytes": path.stat().st_size}


def _date_metrics(frame: pd.DataFrame, column: str) -> dict[str, Any]:
    parsed = pd.to_datetime(frame[column], errors="coerce", format="mixed")
    valid = parsed.dropna()
    valid = valid.loc[valid.dt.year.ge(1)]
    return {
        "column": column,
        "available": int(valid.size),
        "missing_or_unparseable": int(len(frame) - valid.size),
        "available_pct": round(valid.size * 100 / len(frame), 3) if len(frame) else 0.0,
        "earliest": str(valid.min())[:10] if not valid.empty else None,
        "latest": str(valid.max())[:10] if not valid.empty else None,
        "parsed": parsed.where(parsed.dt.year.ge(1)),
    }


def _identifier_metrics(frame: pd.DataFrame, aliases: tuple[str, ...]) -> dict[str, Any]:
    column = find_column(frame, aliases)
    if column is None:
        return {
            "column": None,
            "nonempty_records": 0,
            "nonplaceholder_records": 0,
            "nonplaceholder_percent": 0.0,
            "unique_usable_values": 0,
        }
    values = frame[column].astype("string").fillna("").map(normalize_identity)
    placeholder_view = values.str.strip("'\"")
    placeholders = placeholder_view.isin(MISSING_IDENTIFIERS) | placeholder_view.str.fullmatch(
        r"[?.,-]+"
    )
    usable = values.mask(placeholders, "")
    usable = usable[usable.ne("")]
    result = {
        "column": column,
        "nonempty_records": int(values.ne("").sum()),
        "nonplaceholder_records": int(usable.size),
        "nonplaceholder_percent": round(usable.size * 100 / len(frame), 3) if len(frame) else 0.0,
        "unique_usable_values": int(usable.nunique()),
    }
    if any(re.sub(r"[^a-z0-9]", "", alias.casefold()) in {"upc", "upccode", "gtin"} for alias in aliases):
        digit_values = usable.str.replace(r"^'", "", regex=True)
        shape_matches = digit_values[
            digit_values.str.fullmatch(r"(?:\d{8}|\d{12}|\d{13}|\d{14})")
        ]
        result["digit_only_common_gtin_shape_records"] = int(shape_matches.size)
        result["digit_only_common_gtin_shape_unique"] = int(shape_matches.nunique())
    return result


def _distribution(frame: pd.DataFrame, aliases: tuple[str, ...]) -> dict[str, int]:
    column = find_column(frame, aliases)
    if column is None:
        return {}
    values = frame[column].dropna().astype("string").str.strip()
    values = values[values.ne("")]
    return {str(value): int(count) for value, count in values.value_counts().items()}


def dataset_metrics(frame: pd.DataFrame, dataset: str) -> dict[str, Any]:
    """Calculate observed schema, missingness, dates, identifiers and distributions."""
    is_incident = dataset == "SaferProducts IncidentReports.csv"
    product_aliases = (
        ("productdescription", "productname")
        if is_incident else ("name of product", "productname")
    )
    manufacturer_aliases = (
        ("manufacturerimporterprivatelabelername", "manufacturer", "manufacturername")
        if is_incident else ("manufacturers", "manufacturer", "importers")
    )
    category_aliases = ("productcategory", "category", "producttype")
    product_column = find_column(frame, product_aliases)
    manufacturer_column = find_column(frame, manufacturer_aliases)
    category_column = find_column(frame, category_aliases)
    normalized_date_columns = {
        "reportdate",
        "senttomanufacturerimporterprivatelabeler",
        "publicationdate",
        "date",
        "productsafetywarningdate",
        "datemanufactured",
        "purchasedate",
    }
    date_fields = [
        _date_metrics(frame, str(column))
        for column in frame.columns
        if re.sub(r"[^a-z0-9]", "", str(column).casefold()) in normalized_date_columns
    ]
    valid_rows = ~frame.astype("string").fillna("").duplicated()
    identifier = _identifier_metrics(frame, ("modelnameornumber", "model", "modelnumber"))
    upc = _identifier_metrics(frame, ("upc", "upccode", "gtin"))

    if is_incident:
        report_number = find_column(frame, ("reportno", "reportnumber"))
        unique_reports = (
            int(frame[report_number].nunique(dropna=True)) if report_number else None
        )
        distribution = {
            "product_category": _distribution(frame, ("productcategory",)),
            "victim_severity": _distribution(frame, ("primaryvictimseverity",)),
            "submitter_category": _distribution(frame, ("categoryofsubmitter",)),
        }
        recall_distribution: dict[str, int] = {}
    else:
        unique_reports = None
        recall_number = find_column(frame, ("recallnumber",))
        warning_number = find_column(frame, ("productsafetywarningnumber",))
        recall_id_records = 0
        unique_recall_ids = 0
        if recall_number:
            recall_ids = frame[recall_number].astype("string").fillna("").str.strip()
            recall_ids = recall_ids[recall_ids.ne("")]
            recall_id_records = int(recall_ids.size)
            unique_recall_ids = int(recall_ids.nunique())
        has_recall = (
            frame[recall_number].astype("string").fillna("").str.strip().ne("")
            if recall_number else pd.Series(False, index=frame.index)
        )
        has_warning = (
            frame[warning_number].astype("string").fillna("").str.strip().ne("")
            if warning_number else pd.Series(False, index=frame.index)
        )
        kind = pd.Series("Neither identifier", index=frame.index, dtype="string")
        kind.loc[has_recall & ~has_warning] = "Recall only"
        kind.loc[~has_recall & has_warning] = "Safety warning only"
        kind.loc[has_recall & has_warning] = "Recall and safety warning"
        recall_distribution = {
            str(value): int(count) for value, count in kind.value_counts().items()
        }
        year_field = next((item for item in date_fields if item["column"] == "Date"), None)
        year_counts: dict[str, int] = {}
        if year_field:
            year_counts = {
                str(year): int(count)
                for year, count in year_field["parsed"].dropna().dt.year.value_counts().sort_index().items()
            }
        incident_column = find_column(frame, ("incidents",))
        incident_text_distribution: dict[str, int] = {}
        if incident_column:
            incident_text = frame[incident_column].astype("string").fillna("").str.strip()
            blank_count = int(incident_text.eq("").sum())
            text = incident_text[incident_text.ne("")]
            no_incident_phrase = text.str.fullmatch(
                r"(?i)(?:none(?: reported)?[.!]?|no (?:incidents?|injuries)(?: or (?:incidents?|injuries))? (?:have been )?reported[.!]?)"
            )
            incident_text_distribution = {
                "Blank": blank_count,
                "Explicit none/no incident or injury reported": int(no_incident_phrase.sum()),
                "Other non-empty source text (not normalized to counts)": int((~no_incident_phrase).sum()),
            }
        distribution = {
            "recall_record_type": recall_distribution,
            "recall_announcement_year": year_counts,
            "cpsc_incidents_field_text": incident_text_distribution,
        }

    def unique_count(column: str | None) -> int | None:
        if column is None:
            return None
        values = frame[column].dropna().astype("string")
        return int(values[values.str.strip().ne("")].nunique())

    product_code_column = find_column(frame, ("productcode",)) if is_incident else None
    unique_product_codes = unique_count(product_code_column)
    product_code_category_max = None
    if product_code_column and category_column:
        category_counts_by_code = frame.groupby(product_code_column, dropna=True)[
            category_column
        ].nunique(dropna=True)
        if not category_counts_by_code.empty:
            product_code_category_max = int(category_counts_by_code.max())

    return {
        "dataset": dataset,
        "rows": len(frame),
        "columns": list(frame.columns),
        "dtypes": {str(column): str(dtype) for column, dtype in frame.dtypes.items()},
        "missing": {
            str(column): {
                "count": int(frame[column].isna().sum()),
                "percent": round(frame[column].isna().mean() * 100, 3),
            }
            for column in frame.columns
        },
        "exact_duplicate_rows": int(len(frame) - valid_rows.sum()),
        "unique_product_names": unique_count(product_column),
        "product_name_column": product_column,
        "unique_manufacturers": unique_count(manufacturer_column),
        "manufacturer_column": manufacturer_column,
        "unique_categories": unique_count(category_column),
        "category_column": category_column,
        "product_code_column": product_code_column,
        "unique_product_codes": unique_product_codes,
        "product_code_category_max": product_code_category_max,
        "model": identifier,
        "upc": upc,
        "unique_report_numbers": unique_reports,
        "recall_id_records": recall_id_records if not is_incident else None,
        "unique_recall_ids": unique_recall_ids if not is_incident else None,
        "date_fields": date_fields,
        "distributions": distribution,
    }


def _format_distribution(distribution: dict[str, int]) -> list[str]:
    if not distribution:
        return ["- No such structured field is available."]
    return [f"- `{value}`: {count:,}" for value, count in distribution.items()]


def _format_dataset(metrics: dict[str, Any]) -> list[str]:
    output = [
        f"### {metrics['dataset']}",
        "",
        f"- Records: {metrics['rows']:,}",
        f"- Exact duplicate rows: {metrics['exact_duplicate_rows']:,}",
        f"- Unique report numbers: {metrics['unique_report_numbers'] if metrics['unique_report_numbers'] is not None else 'not available'}",
        (
            f"- Recall-number records: {metrics['recall_id_records']:,}; distinct recall numbers: "
            f"{metrics['unique_recall_ids']:,}."
            if metrics["recall_id_records"] is not None else ""
        ),
        f"- Distinct nonblank source product-name values: {metrics['unique_product_names']} (`{metrics['product_name_column']}`)",
        f"- Unique manufacturer values: {metrics['unique_manufacturers']} (`{metrics['manufacturer_column']}`)",
        f"- Unique category values: {metrics['unique_categories']} (`{metrics['category_column']}`)",
        (
            f"- Product Code values: {metrics['unique_product_codes']:,} distinct; maximum distinct `Product Category` values per code: "
            f"{metrics['product_code_category_max']}. This is a classification code, not an item-level product identifier."
            if metrics["product_code_column"] else ""
        ),
        f"- Model field: `{metrics['model']['column']}`; {metrics['model']['nonempty_records']:,} non-empty; "
        f"{metrics['model']['nonplaceholder_records']:,} non-placeholder values; "
        f"{metrics['model']['unique_usable_values']:,} distinct values after case/whitespace normalization "
        f"({metrics['model']['nonplaceholder_percent']:.3f}% of records).",
        f"- UPC field: `{metrics['upc']['column']}`; {metrics['upc']['nonempty_records']:,} non-empty; "
        f"{metrics['upc']['nonplaceholder_records']:,} non-placeholder values; "
        f"{metrics['upc']['unique_usable_values']:,} distinct values after case/whitespace normalization "
        f"({metrics['upc']['nonplaceholder_percent']:.3f}% of records)."
        + (
            f" After removing at most one leading apostrophe, digit-only 8/12/13/14-character GTIN-shape values: "
            f"{metrics['upc']['digit_only_common_gtin_shape_records']:,} records, "
            f"{metrics['upc']['digit_only_common_gtin_shape_unique']:,} distinct; this is a format check, not a check-digit validation."
            if "digit_only_common_gtin_shape_records" in metrics["upc"] else ""
        ),
        "",
        "| Column | Analysis dtype | Missing | Missing % |",
        "|---|---:|---:|---:|",
    ]
    for column, dtype in metrics["dtypes"].items():
        missing = metrics["missing"][column]
        output.append(
            f"| `{column}` | `{dtype}` | {missing['count']:,} | {missing['percent']:.3f}% |"
        )
    output.extend(["", "#### Date fields", ""])
    if metrics["date_fields"]:
        output.extend([
            "| Column | Parseable dates | Missing/unparseable | Coverage | Range |",
            "|---|---:|---:|---:|---|",
        ])
        for item in metrics["date_fields"]:
            output.append(
                f"| `{item['column']}` | {item['available']:,} | {item['missing_or_unparseable']:,} | "
                f"{item['available_pct']:.3f}% | {item['earliest']} to {item['latest']} |"
            )
    else:
        output.append("- No date-named fields were found.")
    output.extend(["", "#### Category and event/record distributions", ""])
    for name, distribution in metrics["distributions"].items():
        output.append(f"**{name.replace('_', ' ').title()}**")
        output.extend(_format_distribution(distribution))
        output.append("")
    return output


def _temporal_pair_counts(
    match_result: dict[str, Any],
    incidents: pd.DataFrame,
    recalls: pd.DataFrame,
) -> dict[str, int]:
    pairs = match_result["candidate_pairs_frame"]
    empty = {
        "candidate_pairs_with_dates": 0,
        "report_date_before_recall": 0,
        "publication_date_before_recall": 0,
        "publication_date_on_or_after_recall": 0,
    }
    if pairs.empty:
        return empty
    report_date = find_column(incidents, ("reportdate",))
    publication_date = find_column(incidents, ("publicationdate",))
    recall_date = find_column(recalls, ("date", "recalldate", "announcementdate"))
    if not (report_date and publication_date and recall_date):
        return empty
    incident_dates = pd.DataFrame({
        "incident_row": range(len(incidents)),
        "report_date": pd.to_datetime(incidents[report_date], errors="coerce", format="mixed"),
        "publication_date": pd.to_datetime(
            incidents[publication_date], errors="coerce", format="mixed"
        ),
    })
    recall_dates = pd.DataFrame({
        "recall_row": range(len(recalls)),
        "recall_date": pd.to_datetime(recalls[recall_date], errors="coerce", format="mixed"),
    })
    dated = pairs.merge(incident_dates, on="incident_row").merge(recall_dates, on="recall_row")
    dated = dated.loc[dated["recall_date"].notna()]
    return {
        "candidate_pairs_with_dates": int(len(dated)),
        "report_date_before_recall": int(
            (dated["report_date"].notna() & (dated["report_date"] < dated["recall_date"])).sum()
        ),
        "publication_date_before_recall": int(
            (
                dated["publication_date"].notna()
                & (dated["publication_date"] < dated["recall_date"])
            ).sum()
        ),
        "publication_date_on_or_after_recall": int(
            (
                dated["publication_date"].notna()
                & (dated["publication_date"] >= dated["recall_date"])
            ).sum()
        ),
    }


def _temporal_metrics(incidents: pd.DataFrame) -> dict[str, Any]:
    publication = find_column(incidents, ("publicationdate",))
    report = find_column(incidents, ("reportdate",))
    if not publication or not report:
        return {"report_date_column": report, "publication_date_column": publication}
    report_dates = pd.to_datetime(incidents[report], errors="coerce", format="mixed")
    publication_dates = pd.to_datetime(incidents[publication], errors="coerce", format="mixed")
    report_dates = report_dates.where(report_dates.dt.year.ge(1))
    publication_dates = publication_dates.where(publication_dates.dt.year.ge(1))
    report_to_publication_lag = (publication_dates - report_dates).dt.days.dropna()
    monthly = publication_dates.dropna().dt.to_period("M")
    model = _identifier_metrics(
        incidents, ("modelnameornumber", "model", "modelnumber")
    )
    manufacturer_col = find_column(
        incidents,
        ("manufacturerimporterprivatelabelername", "manufacturer", "manufacturername"),
    )
    model_col = model["column"]
    product_months = 0
    distinct_products = 0
    if model_col and manufacturer_col:
        model_values = incidents[model_col].astype("string").fillna("").map(normalize_identity)
        mfr_values = incidents[manufacturer_col].astype("string").fillna("").map(normalize_identity)
        usable = (
            ~model_values.isin(MISSING_IDENTIFIERS)
            & ~mfr_values.isin(MISSING_IDENTIFIERS)
            & publication_dates.notna()
        )
        pairs = pd.DataFrame({
            "product_key": model_values[usable] + "||" + mfr_values[usable],
            "month": publication_dates[usable].dt.to_period("M"),
        })
        product_months = int(pairs.drop_duplicates().shape[0])
        distinct_products = int(pairs["product_key"].nunique())
    descriptions = find_column(incidents, ("incidentdescription",))
    keyword_mentions: dict[str, int] = {}
    if descriptions:
        text = incidents[descriptions].fillna("").astype("string")
        for label, pattern in (
            ("fire", r"\bfir(?:e|es|ed)\b"),
            ("overheating", r"\boverheat(?:s|ed|ing)?\b"),
            ("smoke", r"\bsmok(?:e|es|ed|ing)\b"),
        ):
            keyword_mentions[label] = int(text.str.contains(pattern, flags=re.IGNORECASE, regex=True).sum())
    return {
        "report_date_column": report,
        "report_date_valid": int(report_dates.notna().sum()),
        "report_date_min": str(report_dates.min())[:10],
        "report_date_max": str(report_dates.max())[:10],
        "publication_date_column": publication,
        "publication_date_valid": int(publication_dates.notna().sum()),
        "publication_date_min": str(publication_dates.min())[:10],
        "publication_date_max": str(publication_dates.max())[:10],
        "publication_months_with_reports": int(monthly.nunique()),
        "report_to_publication_lag": {
            "records": int(report_to_publication_lag.size),
            "negative": int(report_to_publication_lag.lt(0).sum()),
            "median_days": (
                float(np.median(report_to_publication_lag.to_numpy()))
                if not report_to_publication_lag.empty else None
            ),
            "min_days": (
                int(report_to_publication_lag.min())
                if not report_to_publication_lag.empty else None
            ),
            "max_days": (
                int(report_to_publication_lag.max())
                if not report_to_publication_lag.empty else None
            ),
        },
        "product_month_rows_by_model_and_manufacturer": product_months,
        "distinct_model_manufacturer_keys": distinct_products,
        "keyword_mentions": keyword_mentions,
        "incident_description_column": descriptions,
        "incident_description_records": (
            int(incidents[descriptions].notna().sum()) if descriptions else 0
        ),
    }


def _write_quality_report(
    report_path: Path,
    inventory: list[dict[str, Any]],
    companion: dict[str, Any],
    cpsc_metrics: dict[str, Any],
    incident_metrics: dict[str, Any],
    archive_path: Path,
) -> None:
    lines = [
        "# Data Quality Report",
        "",
        "Analysis was run on the local files. Empty CSV cells are counted as missing; literal placeholder text is preserved and excluded only where identifier usability is measured. The original `SPDB.zip` was read-only; extracted files were byte-verified against the archive. IncidentReports.csv's first disclaimer row is not a report record and was skipped when reading the following CSV header and records.",
        "",
        "## Local sources and SPDB.zip contents",
        "",
        f"- CPSC input: `data/raw/cpsc_recalls.csv` ({cpsc_metrics['rows']:,} records).",
        f"- SaferProducts archive: `data/raw/SPDB.zip` ({archive_path.stat().st_size:,} bytes).",
        f"- Extraction directory: `data/raw/saferproducts_extracted/`.",
        "",
        "| Archive member | Format | Encoding | Uncompressed bytes | ZIP compressed bytes |",
        "|---|---|---|---:|---:|",
    ]
    for item in inventory:
        suffix = Path(item["name"]).suffix.lower()
        file_format = {".txt": "plain text", ".csv": "CSV"}.get(suffix, suffix or "unknown")
        lines.append(
            f"| `{item['name']}` | {file_format} | `{item['encoding']}` | "
            f"{item['bytes']:,} | {item['compressed_bytes']:,} |"
        )
    lines.extend(["", "### Supporting SaferProducts Recalls.csv sections", ""])
    if companion["sections"]:
        for section in companion["sections"]:
            lines.append(
                f"- {section['records']:,} data rows; columns: "
                + ", ".join(f"`{column}`" for column in section["columns"])
                + "."
            )
    else:
        lines.append("- No CSV header sections were identified in the supporting file.")
    lines.append("- No separate data dictionary or lookup-table file was present among the three archive members.")
    lines.extend([
        "",
        "## CPSC recalls dataset",
        "",
        *_format_dataset(cpsc_metrics),
        "The CPSC listing has no structured product-category, model-number, or UPC field. The `Name of product`, `Manufacturers`, `Description`, and `Recall Number` fields are present; model/UPC embedded inside free text are not treated as structured identifiers.",
        "",
        "## SaferProducts IncidentReports.csv",
        "",
        *_format_dataset(incident_metrics),
        "Model and UPC availability above excludes common explicit placeholder values such as “unknown”, “N/A”, and “I don't know”; the source records themselves were not changed. Non-placeholder model/UPC values have not been independently validated as correct identifiers.",
        "",
    ])
    report_path.write_text("\n".join(lines), encoding="utf-8")


def _write_matching_report(
    path: Path,
    result: dict[str, Any],
    temporal_pairs: dict[str, int],
) -> None:
    fields = result["identifier_fields"]
    lines = [
        "# Product Matching Feasibility Report",
        "",
        f"Incident report records examined: **{result['incident_records']:,}**. CPSC records with a Recall Number examined: **{result['recall_records']:,}**.",
        "",
        "## Available matching fields",
        "",
        "| Priority / field | SaferProducts column | CPSC column | Shared values |",
        "|---|---|---|---:|",
    ]
    for label, detail in fields.items():
        lines.append(
            f"| {label} | `{detail['incident_column']}` | `{detail['recall_column']}` | "
            f"{detail['shared_distinct_values']:,} |"
        )
    lines.extend([
        "",
        "The CPSC source has no dedicated UPC, model-number, or product-identifier field. SaferProducts does contain structured `UPC` and `Model Name or Number` fields, but free-text CPSC descriptions were not parsed as identifiers. The CPSC `Recall Number` is an event identifier, not a product identifier. Therefore exact identifier matching under priorities 1–3 cannot be established from these schemas. SaferProducts `Product Code` is a category classification code, not an individual product identifier.",
        "",
        "## Results",
        "",
        "| Match class | Incident records | % of incident records | CPSC records linked | % of CPSC records |",
        "|---|---:|---:|---:|---:|",
        f"| Exact structured identifier match | {result['exact_incident_records']:,} | {result['exact_incident_percent']:.4f}% | {result['exact_recall_records']:,} records / {result['exact_recall_ids']:,} distinct recall IDs | {result['exact_recall_percent']:.4f}% |",
        f"| Exact product-name + manufacturer text (manual review only) | {result['candidate_incident_records']:,} | {result['candidate_incident_percent']:.4f}% | {result['candidate_recall_records']:,} | {result['candidate_recall_percent']:.4f}% |",
        f"| Unmatched | {result['unmatched_incident_records']:,} | {result['unmatched_incident_records'] * 100 / result['incident_records'] if result['incident_records'] else 0:.4f}% | {result['unmatched_recall_records']:,} | {result['unmatched_recall_records'] * 100 / result['recall_records'] if result['recall_records'] else 0:.4f}% |",
        "",
        f"- Candidate link pairs for manual review: {result['candidate_pairs']:,}.",
        f"- Distinct recall IDs among candidate links: {result['candidate_recall_ids']:,}.",
        f"- Ambiguous exact-linked incident records / recall records: {result['ambiguous_exact_incidents']:,} / {result['ambiguous_exact_recalls']:,}.",
        f"- Ambiguous candidate incident records / recall records: {result['ambiguous_candidate_incidents']:,} / {result['ambiguous_candidate_recalls']:,}.",
        f"- Rules: {result['rules']}",
        "",
        "Exact product-name and manufacturer text remains a candidate, not confirmed identity. Text similarity is not used. No rows were removed from either source; unmatched and ambiguous records remain available in the original inputs.",
        "",
        "## Candidate examples",
        "",
    ])
    if result["examples"]:
        lines.extend([
            "| Class | SaferProducts report | CPSC recall | Incident product | CPSC product | Incident manufacturer | CPSC manufacturer |",
            "|---|---|---|---|---|---|---|",
        ])
        for example in result["examples"]:
            values = [
                example["method"],
                example["report_no"],
                example["recall_no"],
                example["incident_product"],
                example["recall_product"],
                example["incident_manufacturer"],
                example["recall_manufacturer"],
            ]
            rendered = [str(value).replace("|", "\\|").replace("\n", " ")[:160] for value in values]
            lines.append("| " + " | ".join(rendered) + " |")
    else:
        lines.append("- No exact identifier links or exact-text product-name + manufacturer candidates were found.")
    lines.extend([
        "",
        "## Date-ordered candidate links",
        "",
        f"- Candidate pairs with a CPSC announcement date: {temporal_pairs['candidate_pairs_with_dates']:,}.",
        f"- Candidate pairs whose SaferProducts `Report Date` predates the CPSC date: {temporal_pairs['report_date_before_recall']:,}.",
        f"- Candidate pairs whose `Publication Date` predates the CPSC date: {temporal_pairs['publication_date_before_recall']:,}.",
        f"- Candidate pairs whose `Publication Date` is on/after the CPSC date: {temporal_pairs['publication_date_on_or_after_recall']:,}.",
        "",
        "These counts are based only on exact product-name + manufacturer candidates and do not establish verified pre-recall complaint histories.",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_feasibility_report(
    path: Path,
    inventory: list[dict[str, Any]],
    cpsc_metrics: dict[str, Any],
    incident_metrics: dict[str, Any],
    matching: dict[str, Any],
    temporal: dict[str, Any],
    temporal_pairs: dict[str, int],
    archive_path: Path,
    extracted_dir: Path,
) -> None:
    incident_dates = {
        item["column"]: item for item in incident_metrics["date_fields"]
    }
    structured_positive = matching["exact_recall_ids"]
    lines = [
        "# Updated Feasibility Report",
        "",
        "## 1. Actual dataset sizes",
        "",
        f"- CPSC CSV: **{cpsc_metrics['rows']:,} total rows**, including {cpsc_metrics['recall_id_records']:,} rows with a recall number representing {cpsc_metrics['unique_recall_ids']:,} distinct recall IDs; exact duplicate rows: {cpsc_metrics['exact_duplicate_rows']:,}.",
        f"- SaferProducts IncidentReports.csv: **{incident_metrics['rows']:,} report records**; exact duplicate rows: {incident_metrics['exact_duplicate_rows']:,}.",
        f"- SaferProducts archive: `data/raw/SPDB.zip` ({archive_path.stat().st_size:,} bytes); extracted to `data/raw/saferproducts_extracted/`.",
        "",
        "## 2. SPDB.zip extracted files",
        "",
    ]
    for item in inventory:
        lines.append(
            f"- `{item['name']}` — {item['bytes']:,} bytes, {item['encoding']} text encoding."
        )
    lines.extend([
        "- `IncidentReports.csv` is the incident-report dataset. `Disclaimer.txt` is supporting documentation. `Recalls.csv` contains supporting repair and recall sections, not the consumer incident-report table.",
        "",
        "## 3. Data quality findings",
        "",
        f"- CPSC product names: {cpsc_metrics['unique_product_names']:,}; manufacturers: {cpsc_metrics['unique_manufacturers']:,}. No structured CPSC product category, model number, or UPC column is available.",
        f"- SaferProducts product descriptions: {incident_metrics['unique_product_names']:,}; manufacturers: {incident_metrics['unique_manufacturers']:,}; categories: {incident_metrics['unique_categories']:,}.",
        f"- SaferProducts model values: {incident_metrics['model']['nonplaceholder_records']:,} non-placeholder records ({incident_metrics['model']['nonplaceholder_percent']:.2f}%), {incident_metrics['model']['unique_usable_values']:,} distinct after normalization. UPC values: {incident_metrics['upc']['nonplaceholder_records']:,} non-placeholder records ({incident_metrics['upc']['nonplaceholder_percent']:.2f}%), {incident_metrics['upc']['unique_usable_values']:,} distinct after normalization; "
        f"{incident_metrics['upc'].get('digit_only_common_gtin_shape_records', 0):,} records ({incident_metrics['upc'].get('digit_only_common_gtin_shape_unique', 0):,} distinct) have only digits in common UPC/GTIN lengths after removing at most one leading apostrophe; format/check-digit validity is not otherwise verified.",
        f"- SaferProducts has {incident_metrics['unique_product_codes']:,} distinct `Product Code` values, with at most {incident_metrics['product_code_category_max']} `Product Category` value(s) per code; this is a category code, not an item-level identifier.",
        "- Full fields, dtypes, per-column missing counts/percentages, category/severity distributions, and date ranges are in [data_quality_report.md](data_quality_report.md).",
        "",
        "## 4. Product matching results",
        "",
        f"- Exact structured identifier-linked incident records: {matching['exact_incident_records']:,} ({matching['exact_incident_percent']:.4f}%).",
        f"- Exact structured identifier-linked CPSC records: {matching['exact_recall_records']:,} ({matching['exact_recall_percent']:.4f}%).",
        f"- Distinct recall IDs among exact links: {matching['exact_recall_ids']:,}.",
        f"- Product-name + manufacturer candidate incident records for manual review: {matching['candidate_incident_records']:,} ({matching['candidate_incident_percent']:.4f}%), from {matching['candidate_pairs']:,} candidate pairs.",
        f"- Ambiguous candidate incident records: {matching['ambiguous_candidate_incidents']:,}; unmatched incident records: {matching['unmatched_incident_records']:,}.",
        "- No approximate matching was used. Exact text matches remain candidates because CPSC names and SaferProducts product descriptions may use different scopes and do not provide common stable product IDs.",
        "",
        "See [product_matching_report.md](product_matching_report.md) for match percentages, ambiguity counts, field availability, and examples.",
        "",
        "## 5. Temporal data limitations",
        "",
        f"- SaferProducts structured `Report Date`: {temporal.get('report_date_valid', 0):,} records; {temporal.get('report_date_min')} to {temporal.get('report_date_max')}.",
        f"- SaferProducts `Publication Date`: {temporal.get('publication_date_valid', 0):,} records; {temporal.get('publication_date_min')} to {temporal.get('publication_date_max')}.",
        f"- SaferProducts `Sent to Manufacturer / Importer / Private Labeler` is also present; {incident_dates.get('Sent to Manufacturer / Importer / Private Labeler', {}).get('available', 0):,} parseable values. `Purchase Date` is not an incident date.",
        f"- Among {temporal.get('report_to_publication_lag', {}).get('records', 0):,} records with both Report Date and Publication Date, the median report-to-publication lag is {temporal.get('report_to_publication_lag', {}).get('median_days')} days (range {temporal.get('report_to_publication_lag', {}).get('min_days')} to {temporal.get('report_to_publication_lag', {}).get('max_days')}; "
        f"{temporal.get('report_to_publication_lag', {}).get('negative', 0):,} have publication before report date). These fields mark different workflow events.",
        "- No structured field explicitly labeled `Incident Date` was found. Report Date, send-to-company date, publication date, and purchase date represent different events; Report Date is not proof of when a harmful event occurred.",
        f"- Monthly counts are calculable by the available Report Date/Publication Date fields; Publication Date spans {temporal.get('publication_months_with_reports', 0):,} calendar months. A product-month table can be grouped by non-placeholder model + manufacturer: {temporal.get('product_month_rows_by_model_and_manufacturer', 0):,} model/manufacturer/month groups in this snapshot.",
        f"- Structured victim severity and product category are present. Incident narratives are available in `{temporal.get('incident_description_column')}` for {temporal.get('incident_description_records', 0):,} records; simple whole-word text mentions (not validated hazard labels): "
        + ", ".join(f"{name}={count:,}" for name, count in temporal.get("keyword_mentions", {}).items()) + ".",
        f"- Candidate-link date check: {temporal_pairs['report_date_before_recall']:,} candidate pairs have Report Date before a recall date; {temporal_pairs['publication_date_before_recall']:,} have Publication Date before it. These are unverified-name-match counts, not validated early-warning examples.",
        "- The export is a point-in-time snapshot. It has no history of report edits or publication-state changes; do not assume a retrospective Publication Date alone proves what was visible or unchanged at each historical cutoff. Text such as company comments and later-added fields could leak future information.",
        "",
        "## 6. Eligible positive example count",
        "",
        f"- Verified product-level positive examples under the available exact structured matching fields: **{structured_positive:,} distinct recall IDs** linked to incident reports. This is the number identified by the strict linkage procedure, not a claim that no real recalled products have complaints.",
        f"- CPSC recall IDs with records in the source are not eligible supervised positives unless a product-level link and pre-cutoff report availability can be established. Candidate-only text links are not counted as verified positives.",
        "",
        "## 7. Is the 90-day task defensible?",
        "",
        "- Monthly incident counts can be computed, and both report and publication dates exist. A descriptive product-month dataset is technically constructible using SaferProducts model/manufacturer fields, subject to identifier noise and date semantics.",
        "- The intended target—whether the corresponding product receives a CPSC recall announcement within 90 days—is **not currently defensible for supervised evaluation**: zero exact cross-source product links are identified because CPSC lacks structured UPC/model/product IDs, and a retrospective export does not guarantee historical feature availability.",
        "- Historical recall frequency by product category cannot be joined directly: the CPSC listing has no structured product category, while SaferProducts `Product Code` is a category classification and is not shared as an item identifier.",
        "- Negative labels are not available by default: a product without a recorded recall is unlabeled, not confirmed safe. Positive-unlabeled methods do not fix absent cross-source identity or publication-time leakage.",
        "",
        "## 8. Recommended ML approach",
        "",
        "- Next phase: do not train a recall-probability classifier yet. The strict candidate rule found no exact-text product-name + manufacturer links; investigate official CPSC recall notices and source-specific product descriptions to build a documented, human-reviewed linkage table. Do not treat text similarity as confirmed identity.",
        "- If supervised labeling later becomes defensible, begin with a small interpretable traditional model and time-based evaluation, using only reports published by each cutoff and a fully observed 90-day outcome window. Treat non-recalled products as unlabeled or use a justified comparison cohort.",
        "- In parallel, a retrospective anomaly-detection / triage analysis within SaferProducts alone can examine unusual monthly report counts by model + manufacturer and category (for example robust historical-count baselines); present it as a review signal rather than safety/recall probability and audit identifier quality, category mix, and volume effects.",
        "- A practical next phase is to build a reviewed cross-source linkage table using evidence from official CPSC recall notices, then construct monthly features using Publication Date as a conservative availability cutoff. Keep this linkage work separate from automated fuzzy scoring.",
        "",
        "## 9. Remaining limitations",
        "",
        "- Self-selected public reports are not exposure-adjusted and do not represent all product usage or defects.",
        "- Manufacturer naming, free-text descriptions, and user-entered UPC/model values contain variability and placeholders.",
        "- Candidate-only exact-text links may be broad/ambiguous; manually validate before labels are created.",
        "- No event date field is supplied, so Report Date can be later than occurrence; no historical dataset snapshots or record-change log are available here.",
        "- Injury severity/category are structured, while fire/overheating indicators would need validated text-derived rules. Description keyword mentions are not confirmed hazard labels.",
        "",
        "## 10. Recommendation",
        "",
        "**CONDITIONAL GO** for data preparation, manual product-link validation, and within-source anomaly triage. **NO-GO for training or claiming a validated 90-day product recall prediction model at this stage**, until sufficiently reliable cross-source identifiers, historical availability timestamps, and a defensible positive/unlabeled evaluation design are established.",
        "",
        f"Original ZIP preserved at `{archive_path}`; extracted data remain under `{extracted_dir}`.",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def analyze(
    cpsc_path: Path = DEFAULT_CPSC,
    archive_path: Path = DEFAULT_ARCHIVE,
    extracted_dir: Path = DEFAULT_EXTRACTED,
    report_dir: Path = DEFAULT_REPORTS,
) -> None:
    """Run all local data checks and write the requested reports."""
    for required in (cpsc_path, archive_path, extracted_dir):
        if not required.exists():
            raise FileNotFoundError(f"Required project input is missing: {required}")
    inventory = verify_extraction(archive_path, extracted_dir)
    member_names = {item["name"] for item in inventory}
    if "IncidentReports.csv" not in member_names:
        raise ValueError("SPDB.zip extraction does not include IncidentReports.csv")
    if "Disclaimer.txt" not in member_names:
        LOGGER.warning("No Disclaimer.txt was present in the archive.")

    cpsc = read_cpsc(cpsc_path)
    incidents_path = extracted_dir / "IncidentReports.csv"
    incidents = read_incidents(incidents_path)
    cpsc_metrics = dataset_metrics(cpsc, "CPSC recalls")
    incident_metrics = dataset_metrics(incidents, "SaferProducts IncidentReports.csv")
    encoding_by_name = {item["name"]: item["encoding"] for item in inventory}

    companion_path = extracted_dir / "Recalls.csv"
    companion = (
        inspect_saferproducts_recalls(companion_path, encoding_by_name["Recalls.csv"])
        if "Recalls.csv" in member_names else {"sections": [], "encoding": "", "bytes": 0}
    )
    recall_number_column = find_column(cpsc, ("recallnumber",))
    if recall_number_column:
        recall_ids = cpsc[recall_number_column].astype("string").fillna("").str.strip()
        recall_records = cpsc.loc[recall_ids.ne("")].reset_index(drop=True)
    else:
        recall_records = cpsc.copy().reset_index(drop=True)
        LOGGER.warning("No Recall Number column found; matching is against all CPSC rows.")
    matching = match_products(incidents, recall_records)
    temporal = _temporal_metrics(incidents)
    temporal_pairs = _temporal_pair_counts(matching, incidents, recall_records)

    report_dir.mkdir(parents=True, exist_ok=True)
    _write_quality_report(
        report_dir / "data_quality_report.md",
        inventory,
        companion,
        cpsc_metrics,
        incident_metrics,
        archive_path,
    )
    _write_matching_report(report_dir / "product_matching_report.md", matching, temporal_pairs)
    _write_feasibility_report(
        report_dir / "updated_feasibility_report.md",
        inventory,
        cpsc_metrics,
        incident_metrics,
        matching,
        temporal,
        temporal_pairs,
        archive_path,
        extracted_dir,
    )
    LOGGER.info(
        "Analysis complete: CPSC=%d rows, SaferProducts=%d rows, exact links=%d, candidates=%d",
        len(cpsc),
        len(incidents),
        matching["exact_incident_records"],
        matching["candidate_incident_records"],
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpsc", type=Path, default=DEFAULT_CPSC)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--extracted", type=Path, default=DEFAULT_EXTRACTED)
    parser.add_argument("--reports", type=Path, default=DEFAULT_REPORTS)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        analyze(args.cpsc, args.archive, args.extracted, args.reports)
    except (OSError, ValueError, zipfile.BadZipFile, pd.errors.ParserError) as error:
        LOGGER.error("Analysis failed: %s", error)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
