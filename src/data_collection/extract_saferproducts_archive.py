"""Safely extract the official SaferProducts ZIP without altering the source."""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import stat
import tempfile
import zipfile
from pathlib import Path, PurePosixPath, PureWindowsPath

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ARCHIVE = PROJECT_ROOT / "data" / "raw" / "SPDB.zip"
DEFAULT_DESTINATION = PROJECT_ROOT / "data" / "raw" / "saferproducts_extracted"
LOGGER = logging.getLogger(__name__)


def _safe_member_path(name: str) -> PurePosixPath:
    """Validate a ZIP member name and return a relative POSIX path."""
    if not name or "\x00" in name or "\\" in name:
        raise ValueError(f"Unsafe ZIP member path: {name!r}")
    path = PurePosixPath(name)
    raw_parts = name.rstrip("/").split("/")
    if (
        path.is_absolute()
        or any(part in ("", ".", "..") for part in raw_parts)
        or PureWindowsPath(name).drive
    ):
        raise ValueError(f"Unsafe ZIP member path: {name!r}")
    return path


def extract_archive(archive_path: Path = DEFAULT_ARCHIVE, destination: Path = DEFAULT_DESTINATION) -> list[str]:
    """Extract all regular files to a new directory, refusing overwrites."""
    archive_path = archive_path.resolve()
    destination = destination.resolve()
    if not archive_path.is_file():
        raise FileNotFoundError(f"SaferProducts archive does not exist: {archive_path}")
    if destination.exists():
        raise FileExistsError(
            f"Extraction destination already exists: {destination}. "
            "Choose a new destination or move the existing extraction yourself."
        )

    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as archive:
        corrupt_member = archive.testzip()
        if corrupt_member is not None:
            raise ValueError(f"ZIP CRC check failed for member: {corrupt_member}")

        members: list[tuple[zipfile.ZipInfo, PurePosixPath]] = []
        seen: set[str] = set()
        for info in archive.infolist():
            relative = _safe_member_path(info.filename)
            normalized = relative.as_posix().casefold()
            if normalized in seen:
                raise ValueError(f"Duplicate ZIP member path: {info.filename!r}")
            seen.add(normalized)
            mode = info.external_attr >> 16
            file_type = stat.S_IFMT(mode)
            if file_type not in (0, stat.S_IFREG, stat.S_IFDIR):
                raise ValueError(f"Unsupported special-file ZIP member: {info.filename!r}")
            members.append((info, relative))

        # Reject file/directory collisions before creating any extracted data.
        file_paths = {path.as_posix().casefold() for info, path in members if not info.is_dir()}
        for info, path in members:
            if info.is_dir():
                continue
            for parent in path.parents:
                if parent.as_posix().casefold() in file_paths:
                    raise ValueError(f"ZIP member conflicts with a file path: {info.filename!r}")

        with tempfile.TemporaryDirectory(
            prefix=".saferproducts_extract_", dir=destination.parent
        ) as staging_name:
            staging = Path(staging_name)
            extracted: list[str] = []
            for info, relative in members:
                output_path = staging.joinpath(*relative.parts)
                if info.is_dir():
                    output_path.mkdir(parents=True, exist_ok=True)
                    continue
                output_path.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(info) as source, output_path.open("xb") as target:
                    shutil.copyfileobj(source, target, length=1024 * 1024)
                extracted.append(relative.as_posix())

            if destination.exists():
                raise FileExistsError(
                    f"Extraction destination appeared during extraction: {destination}"
                )
            os.rename(staging, destination)
    LOGGER.info("Extracted %d files from %s to %s", len(extracted), archive_path, destination)
    return extracted


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--destination", type=Path, default=DEFAULT_DESTINATION)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        extracted = extract_archive(args.archive, args.destination)
    except (OSError, ValueError, zipfile.BadZipFile, RuntimeError) as error:
        LOGGER.error("Extraction failed: %s", error)
        return 1
    for member in extracted:
        LOGGER.info("Extracted file: %s", member)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
