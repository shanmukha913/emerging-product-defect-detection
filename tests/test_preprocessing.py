"""Focused tests for SaferProducts incident preprocessing."""

import pandas as pd

from src.preprocessing import (
    INCIDENT_DESCRIPTION,
    MANUFACTURER,
    MODEL,
    PUBLICATION_DATE,
    REPORT_DATE,
    SEVERITY,
    clean_incidents,
)


def _source_rows() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Report No.": ["R1", "R2", "R3", "R3"],
            REPORT_DATE: ["01/02/2024", "bad date", "03/04/2024", "03/04/2024"],
            PUBLICATION_DATE: ["02/01/2024", "02/03/2024", "04/03/2024", "04/03/2024"],
            "Sent to Manufacturer / Importer / Private Labeler": ["", "", "", ""],
            "Date Manufactured": ["", "", "", ""],
            "Purchase Date": ["", "", "", ""],
            MANUFACTURER: ["  ACME   INC. ", "Unknown", "Acme Inc.", "Acme Inc."],
            "Brand": ["Bright", "", "Bright", "Bright"],
            MODEL: ["  AB-01  ", "N/A", "AB-01", "AB-01"],
            "UPC": ["00123", "", "", ""],
            "Product Category": ["Kitchen", "", "Kitchen", "Kitchen"],
            "Product Description": ["Lamp", "Fan", "Lamp", "Lamp"],
            INCIDENT_DESCRIPTION: [
                "The appliance caught fire.",
                "It became overheated.",
                "A regular product complaint.",
                "A regular product complaint.",
            ],
            SEVERITY: ["Injury, Seen by Medical Professional", "Unspecified",
                       "No Incident, No Injury", "No Incident, No Injury"],
        },
        dtype="string",
    )


def test_cleaning_preserves_originals_and_removes_only_exact_duplicate_rows():
    cleaned, metrics = clean_incidents(_source_rows())

    assert metrics["source_records"] == 4
    assert metrics["exact_duplicates_removed"] == 1
    assert metrics["records_retained"] == 3
    assert cleaned.loc[0, MANUFACTURER] == "  ACME   INC. "
    assert cleaned.loc[0, MODEL] == "  AB-01  "
    assert cleaned.loc[0, INCIDENT_DESCRIPTION] == "The appliance caught fire."
    assert cleaned.loc[0, "manufacturer_normalized"] == "acme inc."
    assert cleaned.loc[0, "model_normalized"] == "ab-01"
    assert cleaned.loc[1, "manufacturer_normalized"] is pd.NA or pd.isna(
        cleaned.loc[1, "manufacturer_normalized"]
    )
    assert cleaned.duplicated().sum() == 0


def test_dates_are_separate_and_invalid_dates_are_reported_not_dropped():
    cleaned, metrics = clean_incidents(_source_rows())

    assert cleaned.loc[0, "report_date"] == pd.Timestamp("2024-01-02")
    assert cleaned.loc[0, "publication_date"] == pd.Timestamp("2024-02-01")
    assert cleaned.loc[1, "report_date"] is pd.NaT or pd.isna(cleaned.loc[1, "report_date"])
    assert metrics["date_parse_errors"][REPORT_DATE] == 1
    assert metrics["date_parse_errors"][PUBLICATION_DATE] == 0
    assert REPORT_DATE in cleaned.columns and PUBLICATION_DATE in cleaned.columns


def test_severity_and_text_indicators_keep_unknown_as_missing():
    cleaned, _ = clean_incidents(_source_rows())

    assert cleaned.loc[0, "injury_reported"] == True
    assert cleaned.loc[0, "fire_related"] == True
    assert cleaned.loc[0, "overheating_related"] == False
    assert pd.isna(cleaned.loc[1, "injury_reported"])
    assert cleaned.loc[1, "overheating_related"] == True
    assert cleaned.loc[2, "injury_reported"] == False


def test_candidate_key_is_not_a_merged_product_and_missing_model_is_flagged():
    cleaned, metrics = clean_incidents(_source_rows())

    assert cleaned.loc[0, "product_key_candidate"] == "acme inc.||ab-01"
    assert cleaned.loc[1, "product_key_candidate"] is pd.NA or pd.isna(
        cleaned.loc[1, "product_key_candidate"]
    )
    assert cleaned.loc[1, "product_identifier_status"] == "missing_manufacturer_and_model"
    assert metrics["identifier_quality"]["records_missing_both"] == 1
    assert len(cleaned) == 3


def test_size_only_model_is_not_used_as_a_product_key():
    source = _source_rows().iloc[[0]].copy()
    source.loc[source.index[0], MODEL] = "Size 4"

    cleaned, metrics = clean_incidents(source)

    assert cleaned.loc[0, "model_normalized"] == "size 4"
    assert pd.isna(cleaned.loc[0, "product_key_candidate"])
    assert cleaned.loc[0, "product_identifier_status"] == "unreliable_model_identifier"
    assert metrics["identifier_quality"]["records_unreliable_model_identifier"] == 1


def test_conflicting_brand_values_flag_candidate_key_without_merging():
    source = _source_rows().iloc[[0, 0]].copy().reset_index(drop=True)
    source.loc[source.index[1], "Report No."] = "R2"
    source.loc[source.index[1], "Brand"] = "Different brand"

    cleaned, metrics = clean_incidents(source)

    assert len(cleaned) == 2
    assert cleaned["product_identifier_status"].eq("ambiguous_candidate_key").all()
    assert metrics["identifier_quality"]["ambiguous_candidate_key_count"] == 1
