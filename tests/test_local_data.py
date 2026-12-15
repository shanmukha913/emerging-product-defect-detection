"""Tests for the local SaferProducts archive and matching workflow."""

from zipfile import ZipFile

import pandas as pd
import pytest

from src.analysis.analyze_local_data import read_incidents
from src.data_collection.extract_saferproducts_archive import extract_archive
from src.data_processing.matching import match_products


def test_extraction_preserves_archive_and_refuses_existing_destination(tmp_path):
    archive = tmp_path / "SPDB.zip"
    destination = tmp_path / "extracted"
    with ZipFile(archive, "w") as zipped:
        zipped.writestr("nested/IncidentReports.csv", b"Disclaimer\r\nReport No.,Product\r\nR1,Lamp\r\n")
    original_bytes = archive.read_bytes()

    extracted = extract_archive(archive, destination)

    assert extracted == ["nested/IncidentReports.csv"]
    assert (destination / "nested" / "IncidentReports.csv").read_bytes().endswith(b"R1,Lamp\r\n")
    assert archive.read_bytes() == original_bytes
    with pytest.raises(FileExistsError):
        extract_archive(archive, destination)


def test_extraction_rejects_path_traversal(tmp_path):
    archive = tmp_path / "unsafe.zip"
    with ZipFile(archive, "w") as zipped:
        zipped.writestr("../outside.txt", "unsafe")

    with pytest.raises(ValueError, match="Unsafe ZIP member path"):
        extract_archive(archive, tmp_path / "extracted")
    assert not (tmp_path / "outside.txt").exists()


def test_incident_reader_skips_only_the_archive_disclaimer(tmp_path):
    path = tmp_path / "IncidentReports.csv"
    path.write_text(
        '"Disclaimer: Public database terms"\r\n'
        "Report No.,Report Date,UPC\r\n"
        "R1,01/02/2024,00123\r\n",
        encoding="utf-8",
    )

    frame = read_incidents(path)

    assert len(frame) == 1
    assert frame.iloc[0]["Report No."] == "R1"
    assert frame.iloc[0]["UPC"] == "00123"


def test_matching_uses_exact_upc_and_manual_review_candidate_separately():
    incidents = pd.DataFrame({
        "Report No.": ["R1", "R2", "R3"],
        "Product Description": ["Lamp", "Lamp", "Fan"],
        "Manufacturer / Importer / Private Labeler Name": ["Acme", "Acme", "Other"],
        "UPC": ["00123", "99999", "N/A"],
    })
    recalls = pd.DataFrame({
        "Recall Number": ["C1"],
        "Name of product": ["Lamp"],
        "Manufacturers": ["Acme"],
        "UPC": ["00123"],
    })

    result = match_products(incidents, recalls)

    assert result["exact_incident_records"] == 1
    assert result["candidate_incident_records"] == 1
    assert result["unmatched_incident_records"] == 1
    assert result["exact_pairs"].iloc[0]["method"] == "exact UPC"
