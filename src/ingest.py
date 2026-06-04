import hashlib
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

from src.config import (
    BASE_URL,
    BRONZE_PATH,
    HOURLY_VARIABLES,
    LOCATIONS,
    PAST_DAYS,
)

logger = logging.getLogger(__name__)

# ======================
# CONSTANTS
# ======================

MAX_RETRIES = 3
BACKOFF_BASE_SECONDS = 2  # retry waits: 2s


# ======================
# HELPERS
# ======================


def _md5(file_path: Path) -> str:
    """Compute the MD5 hash of a file.

    Args:
        file_path: Path to the file to hash.

    Returns:
        Hexadecimal MD5 digest string.
    """
    return hashlib.md5(file_path.read_bytes()).hexdigest()


def _validate_api_response(data: dict, location_key: str) -> None:
    """Validate that the API response contains all expected hourly variables.

    Args:
        data: Raw JSON response from the API.
        location_key: Location key used in the request (for error context).

    Raises:
        ValueError: If any expected variable is missing from the response.
    """
    returned_vars = set(data.get("hourly", {}).keys())
    expected_vars = set(HOURLY_VARIABLES)
    missing = expected_vars - returned_vars

    if missing:
        raise ValueError(
            f"API response for '{location_key}' is missing expected variables: {missing}. "
            f"The Open-Meteo schema may have changed."
        )

    logger.info("Schema validation passed — all expected variables present.")


def _bronze_already_exists(location_key: str) -> Path | None:
    """Check if a Bronze file for today already exists.

    Prevents redundant API calls if the pipeline is run multiple times
    on the same day.

    Args:
        location_key: Key from LOCATIONS dict in config (e.g. "lorient").

    Returns:
        Path to the existing file, or None if not found.
    """
    today = datetime.now(timezone.utc).strftime("%Y%m%dT")
    existing = list((BRONZE_PATH / location_key).glob(f"*{today}*.json"))
    return existing[0] if existing else None


# ======================
# CORE FUNCTIONS
# ======================


def build_request_params(location_key: str) -> dict:
    """Build the query parameters for the Open-Meteo API request.

    Args:
        location_key: Key from LOCATIONS dict in config (e.g. "lorient").

    Returns:
        Dict of query parameters ready to pass to requests.get().

    Raises:
        ValueError: If location_key is not found in LOCATIONS.
    """
    if location_key not in LOCATIONS:
        raise ValueError(
            f"Unknown location '{location_key}'. "
            f"Available locations: {list(LOCATIONS.keys())}"
        )

    location = LOCATIONS[location_key]

    return {
        "latitude":  location["latitude"],
        "longitude": location["longitude"],
        "hourly":    ",".join(HOURLY_VARIABLES),
        "timezone":  location["timezone"],
        "past_days": PAST_DAYS,
        "forecast_days": 1,
    }


def fetch_weather_data(location_key: str) -> dict:
    """Fetch hourly weather data from the Open-Meteo API for a given location.

    Retries up to MAX_RETRIES times with exponential backoff on transient
    errors (timeouts, 429, 5xx). Fails fast on 4xx client errors.

    Args:
        location_key: Key from LOCATIONS dict in config (e.g. "lorient").

    Returns:
        Raw JSON response as a dict.

    Raises:
        ValueError: If location_key is not found in LOCATIONS.
        requests.HTTPError: If the API returns a non-2xx status after all retries.
        requests.Timeout: If the request times out after all retries.
    """
    params = build_request_params(location_key)

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            logger.info(
                "Fetching data for '%s' (attempt %d/%d)...",
                location_key, attempt, MAX_RETRIES,
            )
            response = requests.get(BASE_URL, params=params, timeout=30)

            # Fail fast on 4xx — retrying won't help, raise outside the retry loop
            if 400 <= response.status_code < 500:
                logger.error("Client error %d for '%s', not retrying.", response.status_code, location_key)
                response.raise_for_status()  # raises HTTPError, caught below with no retry

            response.raise_for_status()
            logger.info("Data fetched successfully for '%s'.", location_key)
            return response.json()

        except requests.HTTPError as e:
            # Re-raise immediately for 4xx — no retry
            if response.status_code < 500:
                raise

            if attempt == MAX_RETRIES:
                logger.error("All %d attempts failed for '%s'.", MAX_RETRIES, location_key)
                raise
            wait = BACKOFF_BASE_SECONDS ** attempt
            logger.warning("Attempt %d failed (%s). Retrying in %ds...", attempt, e, wait)
            time.sleep(wait)

        except requests.Timeout as e:
            if attempt == MAX_RETRIES:
                logger.error("All %d attempts failed for '%s'.", MAX_RETRIES, location_key)
                raise
            wait = BACKOFF_BASE_SECONDS ** attempt
            logger.warning("Attempt %d failed (%s). Retrying in %ds...", attempt, e, wait)
            time.sleep(wait)


def save_bronze(data: dict, location_key: str) -> Path:
    """Persist raw API response to the Bronze layer as a timestamped JSON file.

    Wraps the raw response in a metadata envelope and computes an MD5 hash
    of the saved file for integrity tracking.

    Args:
        data: Raw JSON response from the API.
        location_key: Used to organise output into a per-location subfolder.

    Returns:
        Path to the saved Bronze JSON file.
    """
    _validate_api_response(data, location_key)

    output_dir = BRONZE_PATH / location_key
    output_dir.mkdir(parents=True, exist_ok=True)

    extraction_ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_path = output_dir / f"open_meteo_{location_key}_raw_{extraction_ts}.json"

    location = LOCATIONS[location_key]

    bronze_payload = {
        "metadata": {
            "source":                  "Open-Meteo Forecast API",
            "location_key":            location_key,
            "latitude":                location["latitude"],
            "longitude":               location["longitude"],
            "timezone":                location["timezone"],
            "hourly_variables":        HOURLY_VARIABLES,
            "past_days":               PAST_DAYS,
            "extraction_timestamp_utc": extraction_ts,
        },
        "raw_response": data,
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(bronze_payload, f, ensure_ascii=False, indent=2)

    file_hash = _md5(output_path)
    logger.info("Bronze saved → %s (MD5: %s)", output_path.name, file_hash)

    return output_path


# ======================
# ENTRYPOINT
# ======================


def run_bronze_ingestion(location_key: str) -> Path:
    """Run the full Bronze ingestion for a given location.

    Skips the API call if a Bronze file for today already exists (idempotent).
    Fetches data from the API, validates the schema, and persists the raw
    response to the Bronze layer.

    Args:
        location_key: Key from LOCATIONS dict in config (e.g. "lorient").

    Returns:
        Path to the saved Bronze JSON file.
    """
    existing = _bronze_already_exists(location_key)
    if existing:
        logger.info("Bronze already exists for today, skipping fetch → %s", existing.name)
        return existing

    data = fetch_weather_data(location_key)
    return save_bronze(data, location_key)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run Bronze ingestion.")
    parser.add_argument(
        "--location",
        nargs="+",
        default=list(LOCATIONS.keys()),  # all locations by default
        choices=list(LOCATIONS.keys()),
        help="Location key(s) to ingest. Defaults to all locations.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )

    for location_key in args.location:
        run_bronze_ingestion(location_key)
