import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.config import (
    BRONZE_PATH,
    HOURLY_VARIABLES,
    LOCATIONS,
    SILVER_PATH,
)

logger = logging.getLogger(__name__)


# ======================
# CLEANING REPORT
# ======================


@dataclass
class CleaningReport:
    """Tracks all mutations applied during Silver transformation.

    Attributes:
        location_key: Location this report applies to.
        bronze_row_count: Number of rows loaded from Bronze.
        silver_row_count: Number of rows saved to Silver.
        duplicates_removed: Number of duplicate timestamps dropped.
        nulls_imputed: Null counts per column before imputation.
        nulls_remaining: Null counts per column after imputation.
        negative_values_clamped: Columns where negative values were clamped to 0.
    """
    location_key: str
    bronze_row_count: int = 0
    silver_row_count: int = 0
    duplicates_removed: int = 0
    nulls_imputed: dict = field(default_factory=dict)
    nulls_remaining: dict = field(default_factory=dict)
    negative_values_clamped: list = field(default_factory=list)

    def log_summary(self) -> None:
        logger.info("── Silver Cleaning Report (%s) ──", self.location_key)
        logger.info("  Bronze rows loaded : %d", self.bronze_row_count)
        logger.info("  Silver rows saved  : %d", self.silver_row_count)
        if self.duplicates_removed:
            logger.warning("  Duplicates removed : %d", self.duplicates_removed)
        if any(v > 0 for v in self.nulls_remaining.values()):
            logger.warning("  Nulls remaining    : %s", self.nulls_remaining)
        if self.negative_values_clamped:
            logger.warning("  Negative clamped   : %s", self.negative_values_clamped)

# ======================
# HELPERS
# ======================


def _get_latest_bronze(location_key: str) -> Path:
    """Return the most recent Bronze JSON file for a given location.

    Args:
        location_key: Key from LOCATIONS dict in config (e.g. "lorient").

    Returns:
        Path to the latest Bronze JSON file.

    Raises:
        FileNotFoundError: If no Bronze file exists for this location.
    """
    bronze_dir = BRONZE_PATH / location_key
    files = sorted(bronze_dir.glob(f"open_meteo_{location_key}_raw_*.json"))

    if not files:
        raise FileNotFoundError(
            f"No Bronze file found for '{location_key}' in {bronze_dir}. "
            "Please run ingestion first."
        )

    latest = files[-1]
    logger.info("Loading Bronze file: %s", latest.name)
    return latest


def _load_bronze(file_path: Path) -> dict:
    """Load and parse a Bronze JSON file.

    Args:
        file_path: Path to the Bronze JSON file.

    Returns:
        Parsed Bronze payload as a dict.
    """
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


# ======================
# TRANSFORMATION
# ======================


def _parse_hourly_to_dataframe(bronze_payload: dict) -> pd.DataFrame:
    """Extract the hourly block from a Bronze payload into a raw DataFrame.

    Args:
        bronze_payload: Full Bronze JSON payload including metadata and raw_response.

    Returns:
        Raw DataFrame with one row per hour, untyped.
    """
    hourly = bronze_payload["raw_response"]["hourly"]

    df = pd.DataFrame({
        "datetime":      hourly["time"],
        "temperature_2m": hourly["temperature_2m"],
        "precipitation":  hourly["precipitation"],
        "wind_speed_10m": hourly["wind_speed_10m"],
    })

    logger.info("Parsed %d hourly rows from Bronze.", len(df))
    return df


def _standardise_types(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce all columns to their expected types.

    Datetime is localised to Europe/Paris (CEST-aware).
    Numeric columns are coerced; unparseable values become NaN.

    Args:
        df: Raw DataFrame from Bronze.

    Returns:
        DataFrame with standardised types.
    """
    df["datetime"] = (
        pd.to_datetime(df["datetime"], errors="coerce")
        .dt.tz_localize("Europe/Paris", ambiguous="infer", nonexistent="shift_forward")
    )

    for col in ["temperature_2m", "precipitation", "wind_speed_10m"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def _remove_duplicates(df: pd.DataFrame, report: CleaningReport) -> pd.DataFrame:
    """Remove duplicate timestamps, keeping the first occurrence.

    Args:
        df: Standardised DataFrame.
        report: CleaningReport instance to record mutations.

    Returns:
        DataFrame with duplicates removed.
    """
    before = len(df)
    df = df.drop_duplicates(subset=["datetime"], keep="first")
    report.duplicates_removed = before - len(df)

    if report.duplicates_removed:
        logger.warning("Removed %d duplicate datetime rows.", report.duplicates_removed)

    return df.sort_values("datetime").reset_index(drop=True)


def _handle_nulls(df: pd.DataFrame, report: CleaningReport) -> pd.DataFrame:
    """Impute isolated nulls via forward/back fill (max 1 consecutive hour).

    Nulls spanning more than 1 consecutive hour are left as NaN intentionally
    — they will be visible in quality checks rather than silently filled.

    Args:
        df: DataFrame after duplicate removal.
        report: CleaningReport instance to record mutations.

    Returns:
        DataFrame with isolated nulls imputed.
    """
    numeric_cols = ["temperature_2m", "precipitation", "wind_speed_10m"]

    report.nulls_imputed = df[numeric_cols].isnull().sum().to_dict()

    if any(v > 0 for v in report.nulls_imputed.values()):
        logger.warning("Nulls detected before imputation: %s", report.nulls_imputed)
        for col in numeric_cols:
            df[col] = df[col].ffill(limit=1).bfill(limit=1)

    report.nulls_remaining = df[numeric_cols].isnull().sum().to_dict()

    if any(v > 0 for v in report.nulls_remaining.values()):
        logger.warning(
            "Nulls remaining after imputation (gap > 1h): %s",
            report.nulls_remaining,
        )

    return df


def _clamp_negatives(df: pd.DataFrame, report: CleaningReport) -> pd.DataFrame:
    """Clamp physically impossible negative values to 0.

    Applies to precipitation and wind_speed_10m only.
    Temperature can legitimately be negative.

    Args:
        df: DataFrame after null handling.
        report: CleaningReport instance to record mutations.

    Returns:
        DataFrame with negative values clamped.
    """
    non_negative_cols = ["precipitation", "wind_speed_10m"]

    for col in non_negative_cols:
        mask = df[col] < 0
        if mask.any():
            logger.warning("Clamped %d negative values in '%s' to 0.", mask.sum(), col)
            df[col] = df[col].clip(lower=0)
            report.negative_values_clamped.append(col)

    return df


def _add_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived time columns used downstream in Gold and EDA.

    Args:
        df: Cleaned DataFrame.

    Returns:
        DataFrame with additional columns: date, hour, day_of_week.
    """
    df["date"]        = df["datetime"].dt.date
    df["hour"]        = df["datetime"].dt.hour
    df["day_of_week"] = df["datetime"].dt.day_name()

    return df


# ======================
# PERSISTENCE
# ======================


def _save_silver(df: pd.DataFrame, location_key: str) -> Path:
    """Persist the Silver DataFrame to a per-location Parquet file.

    Args:
        df: Cleaned and standardised DataFrame.
        location_key: Used to organise output into a per-location subfolder.

    Returns:
        Path to the saved Silver Parquet file.
    """
    output_dir = SILVER_PATH / location_key
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / f"open_meteo_{location_key}_hourly.parquet"
    df.to_parquet(output_path, index=False)

    logger.info("Silver saved → %s (%d rows)", output_path.name, len(df))
    return output_path


# ======================
# ENTRYPOINT
# ======================


def run_silver_transformation(location_key: str) -> Path:
    """Run the full Silver transformation for a given location.

    Loads the latest Bronze file, cleans and standardises the data,
    and persists the result to the Silver layer.

    Args:
        location_key: Key from LOCATIONS dict in config (e.g. "lorient").

    Returns:
        Path to the saved Silver Parquet file.
    """
    report = CleaningReport(location_key=location_key)

    bronze_path    = _get_latest_bronze(location_key)
    bronze_payload = _load_bronze(bronze_path)

    df = _parse_hourly_to_dataframe(bronze_payload)
    report.bronze_row_count = len(df)

    df = _standardise_types(df)
    df = _remove_duplicates(df, report)
    df = _handle_nulls(df, report)
    df = _clamp_negatives(df, report)
    df = _add_derived_columns(df)

    report.silver_row_count = len(df)
    report.log_summary()

    return _save_silver(df, location_key)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run Silver transformation.")
    parser.add_argument(
        "--location",
        nargs="+",
        default=list(LOCATIONS.keys()),  # all locations by default
        choices=list(LOCATIONS.keys()),
        help="One or more location keys (e.g. --location lorient paris).",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )

    for location_key in args.location:
        run_silver_transformation(location_key)