"""Download the official SaferProducts public database export ZIP."""

from __future__ import annotations

import argparse
import logging
import zipfile
from pathlib import Path

from src.data_collection.download_common import download_file

URL = "https://www.saferproducts.gov/SPDB.zip"
DEFAULT_OUTPUT = Path(__file__).resolve().parents[2] / "data" / "raw" / "saferproducts_public_export.zip"
LOGGER = logging.getLogger(__name__)


def validate_archive(path: Path) -> None:
    """Check that the official export is a readable ZIP with incident data."""
    try:
        with zipfile.ZipFile(path) as archive:
            members = archive.namelist()
            incident_members = [
                name for name in members if Path(name).name.casefold() == "incidentreports.csv"
            ]
            if not incident_members or archive.testzip() is not None:
                raise ValueError("ZIP is missing IncidentReports.csv or failed its integrity check.")
    except zipfile.BadZipFile as error:
        path.unlink(missing_ok=True)
        raise ValueError(f"Downloaded SaferProducts file is not a valid ZIP archive: {path}") from error
    except ValueError:
        path.unlink(missing_ok=True)
        raise
    LOGGER.info("Validated SaferProducts ZIP; incident data member: %s", incident_members[0])


def collect(output: Path = DEFAULT_OUTPUT, *, force: bool = False) -> Path:
    path = download_file(URL, output, force=force)
    validate_archive(path)
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--force", action="store_true", help="Replace an existing output file.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        collect(args.output, force=args.force)
    except (FileExistsError, RuntimeError, ValueError, OSError) as error:
        LOGGER.error("%s", error)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
