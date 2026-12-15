"""Tests for source-agnostic quality and matching logic."""

import pandas as pd
import pytest

from src.data_collection.download_common import download_file
from src.data_processing.quality import conservative_match_summary, date_summary, find_column


def test_download_refuses_to_replace_existing_output(tmp_path):
    destination = tmp_path / "source.csv"
    destination.write_text("original", encoding="utf-8")
    with pytest.raises(FileExistsError):
        download_file("https://example.invalid/data.csv", destination)
    assert destination.read_text(encoding="utf-8") == "original"


def test_download_saves_bytes_without_transforming_them(tmp_path):
    source = tmp_path / "official.csv"
    destination = tmp_path / "raw.csv"
    source.write_bytes(b"Name,Value\r\nProduct,1\r\n")
    download_file(source.as_uri(), destination)
    assert destination.read_bytes() == source.read_bytes()


def test_find_column_normalizes_spaces_and_case():
    frame = pd.DataFrame({"Incident Date": ["2024-01-02"]})
    assert find_column(frame, ("incidentdate",)) == "Incident Date"


def test_date_summary_ignores_invalid_dates():
    frame = pd.DataFrame({"Date": ["2020-03-01", "not a date", None]})
    assert date_summary(frame, ("date",)) == ("Date", "2020-03-01", "2020-03-01")


def test_conservative_matches_require_product_identifiers():
    incidents = pd.DataFrame({
        "Manufacturer": ["Acme", "Acme", "Other"],
        "Brand": ["Bright", "Bright", "Bright"],
        "Product Name": ["Lamp", "Lamp", "Lamp"],
        "Model": ["M1", "M2", "M1"],
    })
    recalls = pd.DataFrame({
        "Manufacturers": ["Acme"],
        "Name of product": ["Lamp"],
        "Description": ["Bright model M1"],
    })
    result = conservative_match_summary(incidents, recalls)
    assert result["conservative_exact_identity_rows"] == 0
    assert result["potential_manual_review_rows"] == 2
    assert result["unmatched_rows"] == 1


def test_conservative_match_accepts_shared_manufacturer_and_model():
    incidents = pd.DataFrame({
        "Manufacturer": ["Acme", "Acme"],
        "Model": ["M1", "M2"],
    })
    recalls = pd.DataFrame({"Manufacturers": ["Acme"], "Model": ["M1"]})
    result = conservative_match_summary(incidents, recalls)
    assert result["conservative_exact_identity_rows"] == 1
    assert result["potential_manual_review_rows"] == 0
    assert result["unmatched_rows"] == 1
