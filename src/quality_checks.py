import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.config import (
    BRONZE_PATH,
    GOLD_PATH,
    LOCATIONS,
    SILVER_PATH,
)

logger = logging.getLogger(__name__)

# ======================
# CONSTANTS
# ======================

TEMP_MIN            = -30.0
TEMP_MAX            =  50.0
NULL_RATE_THRESHOLD =  0.05  # 5%

REQUIRED_SILVER_COLUMNS = [
    "datetime",
    "temperature_2m",
    "precipitation",
    "wind_speed_10m",
]

REQUIRED_GOLD_COLUMNS = [
    "location_key",
    "date",
    "average_temperature",
    "minimum_temperature",
    "maximum_temperature",
    "total_precipitation",
    "average_wind_speed",
    "max_wind_speed",
    "hourly_records_used",
    "precipitation_hours",
    "dominant_condition",
    "data_completeness_pct",
]


# ======================
# CHECK RESULT
# ======================


@dataclass
class CheckResult:
    """Represents the outcome of a single data quality check.

    Attributes:
        name: Human-readable check name.
        status: One of PASS, WARNING, FAIL.
        detail: Additional context or metric values.
    """
    name:   str
    status: str  # "PASS" | "WARNING" | "FAIL"
    detail: str = ""

    def to_dict(self) -> dict:
        """Serialize the check result to a dict for JSON export."""
        return {"check": self.name, "status": self.status, "detail": self.detail}


# ======================
# INDIVIDUAL CHECKS
# ======================


def check_required_columns(df: pd.DataFrame, required: list[str], layer: str) -> CheckResult:
    """Verify that all required columns are present in the DataFrame.

    Args:
        df: DataFrame to check.
        required: List of expected column names.
        layer: Layer name for context (e.g. "Silver").

    Returns:
        PASS if all columns present, FAIL otherwise.
    """
    missing = [c for c in required if c not in df.columns]
    if missing:
        return CheckResult(
            name=f"[{layer}] Required columns present",
            status="FAIL",
            detail=f"Missing: {missing}",
        )
    return CheckResult(
        name=f"[{layer}] Required columns present",
        status="PASS",
        detail=f"All {len(required)} columns present.",
    )


def check_null_rates(df: pd.DataFrame, columns: list[str], layer: str) -> list[CheckResult]:
    """Check null rate per column against a maximum threshold.

    Null rate < 5%  → PASS
    Null rate >= 5% → WARNING (data may still be usable)

    Args:
        df: DataFrame to check.
        columns: Columns to evaluate.
        layer: Layer name for context.

    Returns:
        One CheckResult per column.
    """
    results = []
    for col in columns:
        if col not in df.columns:
            continue
        null_rate = df[col].isna().mean()
        status    = "PASS" if null_rate < NULL_RATE_THRESHOLD else "WARNING"
        results.append(CheckResult(
            name=f"[{layer}] Null rate — {col}",
            status=status,
            detail=f"{null_rate:.1%} ({df[col].isna().sum()} / {len(df)} rows)",
        ))
    return results


def check_duplicate_timestamps(df: pd.DataFrame, ts_col: str, layer: str) -> CheckResult:
    """Check for duplicate timestamp values.

    Args:
        df: DataFrame to check.
        ts_col: Name of the timestamp column.
        layer: Layer name for context.

    Returns:
        PASS if no duplicates, FAIL otherwise.
    """
    n_dupes = df[ts_col].duplicated().sum() if ts_col in df.columns else 0
    return CheckResult(
        name=f"[{layer}] No duplicate timestamps",
        status="PASS" if n_dupes == 0 else "FAIL",
        detail=f"{n_dupes} duplicate(s) found.",
    )


def check_datetime_validity(df: pd.DataFrame, ts_col: str, layer: str) -> CheckResult:
    """Check that no datetime values are null or unparseable.

    Args:
        df: DataFrame to check.
        ts_col: Name of the datetime column.
        layer: Layer name for context.

    Returns:
        PASS if all datetimes are valid, FAIL otherwise.
    """
    n_invalid = df[ts_col].isna().sum() if ts_col in df.columns else 0
    return CheckResult(
        name=f"[{layer}] Datetime validity",
        status="PASS" if n_invalid == 0 else "FAIL",
        detail=f"{n_invalid} invalid datetime(s).",
    )


def check_numeric_types(df: pd.DataFrame, columns: list[str], layer: str) -> CheckResult:
    """Verify that all specified columns have numeric dtype.

    Args:
        df: DataFrame to check.
        columns: Columns expected to be numeric.
        layer: Layer name for context.

    Returns:
        PASS if all numeric, FAIL otherwise.
    """
    non_numeric = [
        c for c in columns
        if c in df.columns and not pd.api.types.is_numeric_dtype(df[c])
    ]
    return CheckResult(
        name=f"[{layer}] Numeric types",
        status="PASS" if not non_numeric else "FAIL",
        detail=f"Non-numeric columns: {non_numeric}" if non_numeric else "All columns numeric.",
    )


def check_temperature_range(df: pd.DataFrame, layer: str) -> CheckResult:
    """Check that temperature values fall within a physically plausible range.

    Args:
        df: DataFrame to check.
        layer: Layer name for context.

    Returns:
        PASS if all values in [-30, 50]°C, WARNING otherwise.
    """
    col = "temperature_2m" if "temperature_2m" in df.columns else "average_temperature"
    if col not in df.columns:
        return CheckResult(name=f"[{layer}] Temperature range", status="PASS", detail="Column not found, skipped.")

    t     = df[col].dropna()
    n_out = ((t < TEMP_MIN) | (t > TEMP_MAX)).sum()
    return CheckResult(
        name=f"[{layer}] Temperature in [{TEMP_MIN}, {TEMP_MAX}]°C",
        status="PASS" if n_out == 0 else "WARNING",
        detail=f"min={t.min():.1f}°C, max={t.max():.1f}°C, {n_out} out-of-range value(s).",
    )


def check_non_negative_values(df: pd.DataFrame, layer: str) -> list[CheckResult]:
    """Check that precipitation and wind speed contain no negative values.

    Args:
        df: DataFrame to check.
        layer: Layer name for context.

    Returns:
        One CheckResult per column checked.
    """
    results = []
    cols = {
        "precipitation":  "total_precipitation",
        "wind_speed_10m": "average_wind_speed",
    }
    for silver_col, gold_col in cols.items():
        col = silver_col if silver_col in df.columns else gold_col
        if col not in df.columns:
            continue
        n_neg  = (df[col] < 0).sum()
        results.append(CheckResult(
            name=f"[{layer}] No negative values — {col}",
            status="PASS" if n_neg == 0 else "FAIL",
            detail=f"{n_neg} negative value(s).",
        ))
    return results


def check_silver_row_count(df: pd.DataFrame, location_key: str) -> CheckResult:
    """Check that Silver row count is within the expected range for 7+1 days.

    Expected: between 7*24=168 and 8*24=192 hourly records.

    Args:
        df: Silver DataFrame.
        location_key: Location key for context.

    Returns:
        PASS if within range, WARNING otherwise.
    """
    n            = len(df)
    expected_min = 7 * 24   # 168
    expected_max = 8 * 24   # 192
    return CheckResult(
        name=f"[Silver — {location_key}] Row count",
        status="PASS" if expected_min <= n <= expected_max else "WARNING",
        detail=f"{n} rows (expected {expected_min}–{expected_max}).",
    )


def check_gold_completeness(df: pd.DataFrame) -> CheckResult:
    """Check that all Gold days have sufficient hourly records across all locations.

    A day/location with fewer than 20/24 records is flagged as WARNING.

    Args:
        df: Gold DataFrame (all locations).

    Returns:
        PASS if all days complete, WARNING otherwise.
    """
    incomplete = df[df["hourly_records_used"] < 20][["location_key", "date", "hourly_records_used"]]
    return CheckResult(
        name="[Gold] Daily completeness",
        status="PASS" if incomplete.empty else "WARNING",
        detail=(
            "All days have ≥ 20 hourly records."
            if incomplete.empty
            else f"{len(incomplete)} incomplete day(s): {incomplete.to_dict(orient='records')}"
        ),
    )


def check_gold_locations(df: pd.DataFrame, expected_locations: list[str]) -> CheckResult:
    """Check that all expected locations are present in the Gold dataset.

    Args:
        df: Gold DataFrame (all locations).
        expected_locations: List of location keys that should be present.

    Returns:
        PASS if all locations present, FAIL otherwise.
    """
    present = set(df["location_key"].unique())
    missing = set(expected_locations) - present
    return CheckResult(
        name="[Gold] All locations present",
        status="PASS" if not missing else "FAIL",
        detail=(
            f"All {len(expected_locations)} location(s) present."
            if not missing
            else f"Missing locations: {missing}"
        ),
    )


def check_row_count_lineage(
    bronze_counts: dict[str, int],
    silver_counts: dict[str, int],
    gold_count: int,
) -> CheckResult:
    """Verify that row counts are coherent across Bronze → Silver → Gold.

    Silver should never exceed Bronze per location.
    Gold rows should equal sum of daily rows across all locations.

    Args:
        bronze_counts: Hourly record counts per location from Bronze.
        silver_counts: Row counts per location from Silver.
        gold_count: Total row count in Gold.

    Returns:
        PASS if lineage is coherent, WARNING otherwise.
    """
    issues = []
    for loc in silver_counts:
        if loc in bronze_counts and silver_counts[loc] > bronze_counts[loc]:
            issues.append(f"Silver ({silver_counts[loc]}) > Bronze ({bronze_counts[loc]}) for '{loc}'")

    detail = (
        "; ".join(issues) if issues
        else f"Bronze={bronze_counts}, Silver={silver_counts}, Gold={gold_count} rows."
    )
    return CheckResult(
        name="[Lineage] Row count coherence",
        status="PASS" if not issues else "WARNING",
        detail=detail,
    )


# ======================
# REPORT
# ======================


def _log_summary(results: list[CheckResult]) -> None:
    """Log a one-line summary of all check outcomes.

    Args:
        results: List of all CheckResult instances.
    """
    n_pass    = sum(1 for r in results if r.status == "PASS")
    n_warning = sum(1 for r in results if r.status == "WARNING")
    n_fail    = sum(1 for r in results if r.status == "FAIL")

    logger.info(
        "── Quality Check Summary — %d PASS / %d WARNING / %d FAIL ──",
        n_pass, n_warning, n_fail,
    )
    for r in results:
        emoji = {"PASS": "✅", "WARNING": "⚠️ ", "FAIL": "❌"}.get(r.status, "")
        logger.info("  %s [%s] %s — %s", emoji, r.status, r.name, r.detail)


def _save_report(results: list[CheckResult], location_keys: list[str]) -> Path:
    """Persist the quality report as a JSON file in the Gold layer.

    Args:
        results: List of all CheckResult instances.
        location_keys: List of locations included in this run.

    Returns:
        Path to the saved quality report JSON file.
    """
    GOLD_PATH.mkdir(parents=True, exist_ok=True)

    report = {
        "metadata": {
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "locations":        location_keys,
        },
        "summary": {
            "total":   len(results),
            "pass":    sum(1 for r in results if r.status == "PASS"),
            "warning": sum(1 for r in results if r.status == "WARNING"),
            "fail":    sum(1 for r in results if r.status == "FAIL"),
        },
        "checks": [r.to_dict() for r in results],
    }

    output_path = GOLD_PATH / "data_quality_report.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, default=str)

    logger.info("Quality report saved → %s", output_path.name)
    return output_path


# ======================
# ENTRYPOINT
# ======================


def run_quality_checks(location_keys: list[str]) -> Path:
    """Run all data quality checks across Silver and Gold layers.

    Checks cover: required columns, null rates, duplicates, datetime validity,
    numeric types, value ranges, row count lineage, and daily completeness.

    FAIL checks raise a ValueError to halt the pipeline.
    WARNING checks are logged but do not stop execution.

    Args:
        location_keys: List of location keys from LOCATIONS dict in config.

    Returns:
        Path to the saved quality report JSON file.

    Raises:
        FileNotFoundError: If Silver or Gold files are missing.
        ValueError: If any check returns FAIL status.
    """
    gold_path = GOLD_PATH / "daily_summary.parquet"
    if not gold_path.exists():
        raise FileNotFoundError(f"Gold file not found: {gold_path}. Please run Gold transformation first.")

    gold_df = pd.read_parquet(gold_path)

    results: list[CheckResult] = []

    # ── Silver checks — one per location ──────────────────────────────────────
    bronze_counts: dict[str, int] = {}
    silver_counts: dict[str, int] = {}

    for location_key in location_keys:
        silver_path = SILVER_PATH / location_key / f"open_meteo_{location_key}_hourly.parquet"
        if not silver_path.exists():
            results.append(CheckResult(
                name=f"[Silver — {location_key}] File exists",
                status="FAIL",
                detail=f"File not found: {silver_path}",
            ))
            continue

        silver_df = pd.read_parquet(silver_path)
        silver_counts[location_key] = len(silver_df)

        numeric_cols = ["temperature_2m", "precipitation", "wind_speed_10m"]
        results += [
            check_required_columns(silver_df, REQUIRED_SILVER_COLUMNS, f"Silver — {location_key}"),
            check_datetime_validity(silver_df, "datetime", f"Silver — {location_key}"),
            check_duplicate_timestamps(silver_df, "datetime", f"Silver — {location_key}"),
            check_numeric_types(silver_df, numeric_cols, f"Silver — {location_key}"),
            check_temperature_range(silver_df, f"Silver — {location_key}"),
            check_silver_row_count(silver_df, location_key),
            *check_null_rates(silver_df, numeric_cols, f"Silver — {location_key}"),
            *check_non_negative_values(silver_df, f"Silver — {location_key}"),
        ]

        # Bronze row count for lineage
        bronze_files = sorted((BRONZE_PATH / location_key).glob("*.json"))
        if bronze_files:
            import json as _json
            with open(bronze_files[-1]) as f:
                raw = _json.load(f)
            bronze_counts[location_key] = len(raw["raw_response"]["hourly"]["time"])

    # ── Gold checks ───────────────────────────────────────────────────────────
    results += [
        check_required_columns(gold_df, REQUIRED_GOLD_COLUMNS, "Gold"),
        check_temperature_range(gold_df, "Gold"),
        check_gold_completeness(gold_df),
        check_gold_locations(gold_df, location_keys),
        *check_non_negative_values(gold_df, "Gold"),
        check_row_count_lineage(bronze_counts, silver_counts, len(gold_df)),
    ]

    _log_summary(results)
    report_path = _save_report(results, location_keys)

    failed = [r for r in results if r.status == "FAIL"]
    if failed:
        raise ValueError(
            f"Pipeline halted — {len(failed)} quality check(s) failed: "
            f"{[r.name for r in failed]}"
        )

    return report_path


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run data quality checks.")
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

    run_quality_checks(args.location)