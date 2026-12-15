"""Shared download helpers for official public datasets."""

from __future__ import annotations

import logging
import os
import random
import tempfile
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

LOGGER = logging.getLogger(__name__)
USER_AGENT = "emerging-product-defect/0.1 (public research data collection)"


def _retry_delay(response: HTTPError | None, attempt: int) -> float:
    if response is not None:
        retry_after = response.headers.get("Retry-After")
        if retry_after:
            try:
                return max(0.0, float(retry_after))
            except ValueError:
                try:
                    retry_at = parsedate_to_datetime(retry_after)
                    if retry_at.tzinfo is None:
                        retry_at = retry_at.replace(tzinfo=timezone.utc)
                    return max(0.0, (retry_at - datetime.now(timezone.utc)).total_seconds())
                except (TypeError, ValueError, OverflowError):
                    LOGGER.warning("Could not parse Retry-After value: %s", retry_after)
    return min(60.0, 2.0**attempt) + random.uniform(0.0, 0.25)


def download_file(
    url: str,
    destination: Path,
    *,
    retries: int = 5,
    timeout: int = 90,
    force: bool = False,
) -> Path:
    """Download a URL atomically, retaining bytes exactly as served."""
    destination = destination.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not force:
        raise FileExistsError(
            f"{destination} already exists; choose another output path or pass --force to replace it."
        )

    request = Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(retries + 1):
        temporary_path: Path | None = None
        try:
            with urlopen(request, timeout=timeout) as response:
                with tempfile.NamedTemporaryFile(
                    mode="wb", dir=destination.parent, prefix=f".{destination.name}.", delete=False
                ) as temporary:
                    temporary_path = Path(temporary.name)
                    while True:
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        temporary.write(chunk)
            if force:
                os.replace(temporary_path, destination)
            else:
                os.link(temporary_path, destination)
                temporary_path.unlink()
            LOGGER.info("Saved official source bytes to %s", destination)
            return destination
        except FileExistsError as error:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
            if destination.exists() and not force:
                raise FileExistsError(
                    f"{destination} appeared during download; refusing to replace it."
                ) from error
            raise
        except HTTPError as error:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
            retryable = error.code == 429 or 500 <= error.code < 600
            if not retryable or attempt == retries:
                raise RuntimeError(f"Download failed with HTTP {error.code} for {url}") from error
            delay = _retry_delay(error, attempt)
            LOGGER.warning("HTTP %s; retrying in %.1f seconds", error.code, delay)
            time.sleep(delay)
        except (URLError, TimeoutError) as error:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
            if attempt == retries:
                raise RuntimeError(f"Download failed for {url}: {error}") from error
            delay = _retry_delay(None, attempt)
            LOGGER.warning("Network error; retrying in %.1f seconds: %s", delay, error)
            time.sleep(delay)
        except OSError as error:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
            raise RuntimeError(f"Could not save downloaded file to {destination}: {error}") from error

    raise RuntimeError(f"Download failed after {retries + 1} attempts: {url}")
