"""Reusable data quality and exact-field matching helpers."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from typing import Any

import pandas as pd


def normalized_column_map(frame: pd.DataFrame) -> dict[str, str]:
    """Map normalized column labels to their original labels."""
    return {
        re.sub(r"[^a-z0-9]", "", str(column).casefold()): str(column)
        for column in frame.columns
    }


def find_column(frame: pd.DataFrame, aliases: Iterable[str]) -> str | None:
    """Find a column by normalized exact alias."""
    columns = normalized_column_map(frame)
    return next((columns[re.sub(r"[^a-z0-9]", "", alias.casefold())] for alias in aliases
                 if re.sub(r"[^a-z0-9]", "", alias.casefold()) in columns), None)


def normalize_identity(value: Any) -> str:
    """Normalize whitespace and case while preserving exact textual identity."""
    if pd.isna(value):
        return ""
    text = unicodedata.normalize("NFKC", str(value)).casefold().strip()
    return re.sub(r"\s+", " ", text)


def date_summary(frame: pd.DataFrame, aliases: Iterable[str]) -> tuple[str | None, str | None, str | None]:
    """Return date column and parseable minimum/maximum ISO dates."""
    column = find_column(frame, aliases)
    if column is None:
        return None, None, None
    parsed = pd.to_datetime(frame[column], errors="coerce", utc=True)
    valid = parsed.dropna()
    if valid.empty:
        return column, None, None
    return column, valid.min().date().isoformat(), valid.max().date().isoformat()


def conservative_match_summary(
    incidents: pd.DataFrame, recalls: pd.DataFrame
) -> dict[str, Any]:
    """Compare exact normalized product identifiers; no fuzzy matching is used."""
    fields = {
        "manufacturer": (
            (
                "manufacturer", "manufacturername", "manufacturerimporterprivatelabelername",
                "company", "brandcompany",
            ),
            ("manufacturers", "manufacturer", "importers", "distributors", "companyname"),
        ),
        "brand": (("brand", "brandname"), ("brand", "brandname")),
        "product": (("product", "productname", "productdescription"), ("product", "name of product")),
        "model": (("model", "modelnumber", "modelno", "modelname"), ("model", "modelnumber")),
        "upc": (("upc", "upccode", "gtin"), ("upc", "upccode", "gtin")),
    }
    incident_columns = {
        key: find_column(incidents, aliases[0]) for key, aliases in fields.items()
    }
    recall_columns = {
        key: find_column(recalls, aliases[1]) for key, aliases in fields.items()
    }

    incident_keys: dict[str, set[str]] = {}
    recall_keys: dict[str, set[str]] = {}
    incident_key_values: dict[str, pd.Series] = {}
    for key in fields:
        left_column = incident_columns[key]
        right_column = recall_columns[key]
        incident_key_values[key] = (
            incidents[left_column].map(normalize_identity)
            if left_column else pd.Series("", index=incidents.index)
        )
        incident_keys[key] = set(incident_key_values[key]) - {""}
        recall_keys[key] = (
            set(recalls[right_column].map(normalize_identity)) - {""}
            if right_column else set()
        )

    field_overlap = {
        key: {
            "incident_column": incident_columns[key],
            "recall_column": recall_columns[key],
            "shared_distinct_values": len(incident_keys[key] & recall_keys[key]),
        }
        for key in fields
    }

    # Model/UPC alone are candidates. Verified exact-field matches require
    # a shared manufacturer plus model/UPC, or manufacturer + brand + product.
    incident_mfr = incident_key_values["manufacturer"]
    matched_exact = pd.Series(False, index=incidents.index)
    matched_candidate = pd.Series(False, index=incidents.index)
    matched_mfr = incident_mfr.isin(recall_keys["manufacturer"]) & incident_mfr.ne("")
    for identifier in ("model", "upc"):
        vals = incident_key_values[identifier]
        shared = vals.isin(recall_keys[identifier]) & vals.ne("")
        matched_exact |= shared & matched_mfr
        matched_candidate |= shared
    brand = incident_key_values["brand"]
    product = incident_key_values["product"]
    shared_brand = brand.isin(recall_keys["brand"]) & brand.ne("")
    shared_product = product.isin(recall_keys["product"]) & product.ne("")
    matched_exact |= matched_mfr & shared_brand & shared_product
    matched_candidate |= shared_brand & shared_product
    matched_candidate |= matched_mfr & shared_product

    # Dedupe the incident side by exact raw row to avoid counting repeated rows
    # as multiple distinct cases in the summary.
    row_mask = ~incidents.astype("string").fillna("").duplicated()
    exact_count = int((matched_exact & row_mask).sum())
    candidate_count = int((matched_candidate & ~matched_exact & row_mask).sum())
    distinct_count = int(row_mask.sum())
    return {
        "incident_rows": len(incidents),
        "distinct_incident_rows": distinct_count,
        "conservative_exact_identity_rows": exact_count,
        "potential_manual_review_rows": candidate_count,
        "unmatched_rows": max(0, distinct_count - exact_count - candidate_count),
        "field_overlap": field_overlap,
        "rules": (
            "Exact-field identity: shared manufacturer plus model or UPC, or shared "
            "manufacturer + brand + product name. Candidate: shared manufacturer + "
            "product name, shared brand + product name, or shared model/UPC regardless "
            "of manufacturer. No fuzzy matching."
        ),
    }
