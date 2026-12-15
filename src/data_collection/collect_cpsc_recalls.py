"""Download the official CPSC recall listing CSV."""

from __future__ import annotations

import argparse
import csv
import logging
from pathlib import Path
from urllib.request import Request, urlopen

from src.data_collection.download_common import download_file

URL = "https://www.cpsc.gov/s3fs-public/recall-data/recalls_recall_listing.csv"
DEFAULT_OUTPUT = Path(__file__).resolve().parents[2] / "data" / "raw" / "cpsc_recalls.csv"
LOGGER = logging.getLogger(__name__)


def validate_csv(path: Path) -> None:
    """Reject an empty or non-CSV response without transforming its contents."""
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream), None)
    if not header or not any(name.strip() for name in header):
        path.unlink(missing_ok=True)
        raise ValueError(f"Downloaded CPSC file has no usable CSV header: {path}")
    LOGGER.info("Validated CPSC CSV header with %d columns", len(header))


def collect(output: Path = DEFAULT_OUTPUT, *, force: bool = False) -> Path:
    path = download_file(URL, output, force=force)
    validate_csv(path)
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
