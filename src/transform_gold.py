import logging
from pathlib import Path

import pandas as pd

from src.config import (
    GOLD_PATH,
    LOCATIONS,
    SILVER_PATH,
)

logger = logging.getLogger(__name__)


# ======================
# HELPERS
# ======================


def _load_silver(location_key: str) -> pd.DataFrame:
    """Load the Silver Parquet file for a given location.

    Args:
        location_key: Key from LOCATIONS dict in config (e.g. "lorient").

    Returns:
        Silver DataFrame with hourly weather records and a location_key column.

    Raises:
        FileNotFoundError: If no Silver file exists for this location.
    """
    input_path = SILVER_PATH / location_key / f"open_meteo_{location_key}_hourly.parquet"

    if not input_path.exists():
        raise FileNotFoundError(
            f"Silver file not found for '{location_key}' at {input_path}. "
            "Please run Silver transformation first."
        )

    logger.info("Loading Silver file: %s", input_path.name)
    df = pd.read_parquet(input_path)
    df["location_key"] = location_key
    return df


def _dominant_condition(group: pd.DataFrame) -> str:
    """Derive a human-readable dominant weather condition for a day.

    Rules applied in priority order:
        1. Rainy   — total precipitation > 5mm
        2. Showery — total precipitation > 0.5mm
        3. Windy   — average wind speed > 40 km/h
        4. Clear   — default

    Args:
        group: DataFrame slice for a single day.

    Returns:
        Dominant weather condition as a string.
    """
    total_precip = group["precipitation"].sum()
    avg_wind     = group["wind_speed_10m"].mean()

    if total_precip > 5.0:
        return "Rainy"
    if total_precip > 0.5:
        return "Showery"
    if avg_wind > 40.0:
        return "Windy"
    return "Clear"


# ======================
# TRANSFORMATION
# ======================


def _build_daily_aggregations(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate Silver hourly data into daily Gold summaries.

    Each row represents one calendar day per location. Aggregations include
    temperature statistics, precipitation totals, wind metrics, and derived
    fields. The location_key column allows multi-city comparison.

    Args:
        df: Silver DataFrame with hourly weather records (all locations combined).

    Returns:
        Gold DataFrame with one row per day per location.
    """
    # Core aggregations — group by location + date
    gold = (
        df.groupby(["location_key", "date"])
        .agg(
            average_temperature = ("temperature_2m", "mean"),
            minimum_temperature = ("temperature_2m", "min"),
            maximum_temperature = ("temperature_2m", "max"),
            total_precipitation = ("precipitation",  "sum"),
            average_wind_speed  = ("wind_speed_10m", "mean"),
            max_wind_speed      = ("wind_speed_10m", "max"),
            hourly_records_used = ("datetime",       "count"),
        )
        .reset_index()
    )

    # Precipitation hours — number of hours with meaningful rainfall (> 0.1mm)
    precip_hours = (
        df[df["precipitation"] > 0.1]
        .groupby(["location_key", "date"])
        .size()
        .rename("precipitation_hours")
        .reset_index()
    )
    gold = gold.merge(precip_hours, on=["location_key", "date"], how="left")
    gold["precipitation_hours"] = gold["precipitation_hours"].fillna(0).astype(int)

    # Dominant weather condition per location per day
    conditions = (
        df.groupby(["location_key", "date"])
        .apply(_dominant_condition, include_groups=False)
        .rename("dominant_condition")
        .reset_index()
    )
    gold = gold.merge(conditions, on=["location_key", "date"], how="left")

    # Data completeness — % of expected 24 hourly records present
    gold["data_completeness_pct"] = (gold["hourly_records_used"] / 24 * 100).round(1)

    # Round numeric columns for readability
    numeric_cols = [
        "average_temperature",
        "minimum_temperature",
        "maximum_temperature",
        "total_precipitation",
        "average_wind_speed",
        "max_wind_speed",
    ]
    gold[numeric_cols] = gold[numeric_cols].round(2)

    # Reorder columns — location_key and date first
    col_order = ["location_key", "date"] + [c for c in gold.columns if c not in ["location_key", "date"]]
    return gold[col_order]


# ======================
# PERSISTENCE
# ======================


def _save_gold(df: pd.DataFrame) -> Path:
    """Persist the unified Gold DataFrame to a single Parquet file.

    All locations are stored in one file with a location_key column.
    This design simplifies downstream consumption in PowerBI or EDA notebooks.

    Args:
        df: Daily aggregated Gold DataFrame (all locations combined).

    Returns:
        Path to the saved Gold Parquet file.
    """
    GOLD_PATH.mkdir(parents=True, exist_ok=True)

    output_path = GOLD_PATH / "daily_summary.parquet"
    df.to_parquet(output_path, index=False)

    logger.info(
        "Gold saved → %s (%d rows, %d location(s))",
        output_path.name,
        len(df),
        df["location_key"].nunique(),
    )
    return output_path


# ======================
# ENTRYPOINT
# ======================


def run_gold_transformation(location_keys: list[str]) -> Path:
    """Run the full Gold transformation for one or more locations.

    Loads Silver data for each location, combines them, computes daily
    aggregations, and persists the result to a single Gold Parquet file.

    Args:
        location_keys: List of location keys from LOCATIONS dict in config.

    Returns:
        Path to the saved Gold Parquet file.
    """
    all_silver = []
    for location_key in location_keys:
        df = _load_silver(location_key)
        all_silver.append(df)

    combined = pd.concat(all_silver, ignore_index=True)
    gold     = _build_daily_aggregations(combined)

    logger.info(
        "Gold aggregation complete — %d days × %d location(s), min completeness: %s%%",
        gold["date"].nunique(),
        gold["location_key"].nunique(),
        gold["data_completeness_pct"].min(),
    )

    return _save_gold(gold)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run Gold transformation.")
    parser.add_argument(
        "--location",
        nargs="+",
        default=list(LOCATIONS.keys()),  # all locations by default
        choices=list(LOCATIONS.keys()),
        help="One or more location keys. Defaults to all locations.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )

    run_gold_transformation(args.location)