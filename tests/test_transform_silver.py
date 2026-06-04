from datetime import date

import pandas as pd
import pytest

from src.transform_silver import (
    CleaningReport,
    _add_derived_columns,
    _clamp_negatives,
    _handle_nulls,
    _parse_hourly_to_dataframe,
    _remove_duplicates,
    _standardise_types,
)


# ======================
# FIXTURES
# ======================


@pytest.fixture
def raw_bronze_payload() -> dict:
    """Minimal valid Bronze payload with 5 hourly records."""
    return {
        "raw_response": {
            "hourly": {
                "time":           ["2026-05-28T00:00", "2026-05-28T01:00", "2026-05-28T02:00",
                                   "2026-05-28T03:00", "2026-05-28T04:00"],
                "temperature_2m": [14.5, 14.1, 13.8, 13.5, 13.2],
                "precipitation":  [0.0,  0.1,  0.0,  0.0,  0.2],
                "wind_speed_10m": [12.0, 11.5, 10.8, 10.2, 9.9],
            }
        }
    }


@pytest.fixture
def clean_df() -> pd.DataFrame:
    """Small clean DataFrame after type standardisation."""
    df = pd.DataFrame({
        "datetime":       pd.to_datetime(["2026-05-28T00:00", "2026-05-28T01:00",
                                          "2026-05-28T02:00", "2026-05-28T03:00"]),
        "temperature_2m": [14.5, 14.1, 13.8, 13.5],
        "precipitation":  [0.0,  0.1,  0.0,  0.0],
        "wind_speed_10m": [12.0, 11.5, 10.8, 10.2],
    })
    df["datetime"] = df["datetime"].dt.tz_localize("Europe/Paris", ambiguous="infer")
    return df


@pytest.fixture
def report() -> CleaningReport:
    return CleaningReport(location_key="lorient")


# ======================
# _parse_hourly_to_dataframe
# ======================


def test_parse_hourly_to_dataframe_shape(raw_bronze_payload):
    """Returns a DataFrame with the correct shape."""
    df = _parse_hourly_to_dataframe(raw_bronze_payload)
    assert df.shape == (5, 4)
    assert list(df.columns) == ["datetime", "temperature_2m", "precipitation", "wind_speed_10m"]


def test_parse_hourly_to_dataframe_values(raw_bronze_payload):
    """Returns correct values from the Bronze payload."""
    df = _parse_hourly_to_dataframe(raw_bronze_payload)
    assert df["temperature_2m"].iloc[0] == 14.5
    assert df["precipitation"].iloc[1]  == 0.1


# ======================
# _standardise_types
# ======================


def test_standardise_types_datetime_is_timezone_aware(raw_bronze_payload):
    """Datetime column should be timezone-aware after standardisation."""
    df = _parse_hourly_to_dataframe(raw_bronze_payload)
    df = _standardise_types(df)
    assert df["datetime"].dt.tz is not None


def test_standardise_types_numeric_columns(raw_bronze_payload):
    """Numeric columns should have float dtype after standardisation."""
    df = _parse_hourly_to_dataframe(raw_bronze_payload)
    df = _standardise_types(df)
    for col in ["temperature_2m", "precipitation", "wind_speed_10m"]:
        assert pd.api.types.is_numeric_dtype(df[col])


def test_standardise_types_coerces_invalid_values():
    """Unparseable numeric values should become NaN."""
    df = pd.DataFrame({
        "datetime":       ["2026-05-28T00:00"],
        "temperature_2m": ["not_a_number"],
        "precipitation":  [0.0],
        "wind_speed_10m": [10.0],
    })
    df = _standardise_types(df)
    assert pd.isna(df["temperature_2m"].iloc[0])


# ======================
# _remove_duplicates
# ======================


def test_remove_duplicates_removes_exact_duplicates(clean_df, report):
    """Duplicate timestamps should be removed, keeping the first occurrence."""
    df_with_dupes = pd.concat([clean_df, clean_df.iloc[[0]]], ignore_index=True)
    df_clean = _remove_duplicates(df_with_dupes, report)

    assert len(df_clean) == len(clean_df)
    assert report.duplicates_removed == 1


def test_remove_duplicates_no_change_on_clean_data(clean_df, report):
    """Clean data should pass through unchanged."""
    df_clean = _remove_duplicates(clean_df.copy(), report)

    assert len(df_clean) == len(clean_df)
    assert report.duplicates_removed == 0


def test_remove_duplicates_result_is_sorted(clean_df, report):
    """Result should be sorted by datetime ascending."""
    df_shuffled = clean_df.sample(frac=1, random_state=42).reset_index(drop=True)
    df_clean    = _remove_duplicates(df_shuffled, report)

    assert df_clean["datetime"].is_monotonic_increasing


# ======================
# _handle_nulls
# ======================


def test_handle_nulls_imputes_isolated_null(clean_df, report):
    """A single isolated null should be imputed via ffill."""
    df = clean_df.copy()
    df.loc[1, "temperature_2m"] = None

    df_imputed = _handle_nulls(df, report)

    assert df_imputed["temperature_2m"].isna().sum() == 0
    assert report.nulls_imputed["temperature_2m"] == 1


def test_handle_nulls_leaves_large_gaps_as_nan(report):
    """Consecutive nulls spanning 3+ rows should not be fully imputed."""
    # Gap of 3 consecutive nulls — ffill fills index 1, bfill fills index 3, index 2 stays NaN
    df = pd.DataFrame({
        "datetime": pd.to_datetime([
            "2026-05-28T00:00", "2026-05-28T01:00", "2026-05-28T02:00",
            "2026-05-28T03:00", "2026-05-28T04:00", "2026-05-28T05:00",
        ]).tz_localize("Europe/Paris", ambiguous="infer"),
        "temperature_2m": [14.5, None, None, None, 13.5, 13.2],
        "precipitation":  [0.0] * 6,
        "wind_speed_10m": [12.0] * 6,
    })

    df_result = _handle_nulls(df, report)

    assert df_result["temperature_2m"].isna().sum() >= 1


def test_handle_nulls_no_mutation_on_clean_data(clean_df, report):
    """Clean data with no nulls should be unchanged."""
    df_result = _handle_nulls(clean_df.copy(), report)
    assert df_result["temperature_2m"].isna().sum() == 0


# ======================
# _clamp_negatives
# ======================


def test_clamp_negatives_fixes_precipitation(clean_df, report):
    """Negative precipitation values should be clamped to 0."""
    df = clean_df.copy()
    df.loc[0, "precipitation"] = -0.5

    df_result = _clamp_negatives(df, report)

    assert df_result["precipitation"].min() >= 0
    assert "precipitation" in report.negative_values_clamped


def test_clamp_negatives_fixes_wind_speed(clean_df, report):
    """Negative wind speed values should be clamped to 0."""
    df = clean_df.copy()
    df.loc[0, "wind_speed_10m"] = -3.0

    df_result = _clamp_negatives(df, report)

    assert df_result["wind_speed_10m"].min() >= 0
    assert "wind_speed_10m" in report.negative_values_clamped


def test_clamp_negatives_does_not_modify_temperature(clean_df, report):
    """Negative temperature values should NOT be clamped (physically valid)."""
    df = clean_df.copy()
    df.loc[0, "temperature_2m"] = -5.0

    df_result = _clamp_negatives(df, report)

    assert df_result["temperature_2m"].iloc[0] == -5.0
    assert "temperature_2m" not in report.negative_values_clamped


# ======================
# _add_derived_columns
# ======================


def test_add_derived_columns_adds_date_and_hour(clean_df):
    """Should add date, hour, and day_of_week columns."""
    df = _add_derived_columns(clean_df.copy())

    assert "date"        in df.columns
    assert "hour"        in df.columns
    assert "day_of_week" in df.columns


def test_add_derived_columns_correct_values(clean_df):
    """Derived columns should contain correct values."""
    df = _add_derived_columns(clean_df.copy())

    assert df["hour"].iloc[0]        == 0
    assert df["hour"].iloc[1]        == 1
    assert df["date"].iloc[0]        == date(2026, 5, 28)
    assert df["day_of_week"].iloc[0] == "Thursday"