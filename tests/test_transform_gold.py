from datetime import date

import pandas as pd
import pytest

from src.transform_gold import (
    _build_daily_aggregations,
    _dominant_condition,
)


# ======================
# FIXTURES
# ======================


@pytest.fixture
def silver_df() -> pd.DataFrame:
    """Two full days of hourly Silver data for Lorient."""
    hours_day1 = pd.date_range("2026-05-28 00:00", periods=24, freq="h", tz="Europe/Paris")
    hours_day2 = pd.date_range("2026-05-29 00:00", periods=24, freq="h", tz="Europe/Paris")
    datetimes  = hours_day1.tolist() + hours_day2.tolist()

    return pd.DataFrame({
        "datetime":       datetimes,
        "temperature_2m": [15.0] * 24 + [10.0] * 24,
        "precipitation":  [0.0]  * 20 + [1.0] * 4 + [0.0] * 24,
        "wind_speed_10m": [12.0] * 24 + [45.0] * 24,
        "date":           [date(2026, 5, 28)] * 24 + [date(2026, 5, 29)] * 24,
        "hour":           list(range(24)) * 2,
        "location_key":   ["lorient"] * 48,
    })


# ======================
# _dominant_condition
# ======================


def test_dominant_condition_rainy():
    """Returns 'Rainy' when total precipitation exceeds 5mm."""
    group = pd.DataFrame({
        "precipitation":  [1.0] * 6,   # 6mm total
        "wind_speed_10m": [10.0] * 6,
    })
    assert _dominant_condition(group) == "Rainy"


def test_dominant_condition_showery():
    """Returns 'Showery' when total precipitation is between 0.5mm and 5mm."""
    group = pd.DataFrame({
        "precipitation":  [0.2] * 4,   # 0.8mm total
        "wind_speed_10m": [10.0] * 4,
    })
    assert _dominant_condition(group) == "Showery"


def test_dominant_condition_windy():
    """Returns 'Windy' when average wind speed exceeds 40 km/h and precipitation is low."""
    group = pd.DataFrame({
        "precipitation":  [0.0] * 4,
        "wind_speed_10m": [45.0] * 4,
    })
    assert _dominant_condition(group) == "Windy"


def test_dominant_condition_clear():
    """Returns 'Clear' when no significant precipitation or wind."""
    group = pd.DataFrame({
        "precipitation":  [0.0] * 4,
        "wind_speed_10m": [10.0] * 4,
    })
    assert _dominant_condition(group) == "Clear"


def test_dominant_condition_rain_takes_priority_over_wind():
    """Rain condition should take priority over wind."""
    group = pd.DataFrame({
        "precipitation":  [2.0] * 4,   # 8mm — Rainy
        "wind_speed_10m": [50.0] * 4,  # also Windy
    })
    assert _dominant_condition(group) == "Rainy"


# ======================
# _build_daily_aggregations
# ======================


def test_build_daily_aggregations_row_count(silver_df):
    """Should return one row per calendar day."""
    gold = _build_daily_aggregations(silver_df)
    assert len(gold) == 2


def test_build_daily_aggregations_columns_present(silver_df):
    """All required Gold columns should be present."""
    gold = _build_daily_aggregations(silver_df)
    expected = [
        "date", "average_temperature", "minimum_temperature", "maximum_temperature",
        "total_precipitation", "average_wind_speed", "max_wind_speed",
        "hourly_records_used", "precipitation_hours", "dominant_condition",
        "data_completeness_pct",
    ]
    for col in expected:
        assert col in gold.columns, f"Missing column: {col}"


def test_build_daily_aggregations_temperature_values(silver_df):
    """Temperature aggregations should be correct for day 1."""
    gold = _build_daily_aggregations(silver_df)
    day1 = gold[gold["date"] == date(2026, 5, 28)].iloc[0]

    assert day1["average_temperature"] == 15.0
    assert day1["minimum_temperature"] == 15.0
    assert day1["maximum_temperature"] == 15.0


def test_build_daily_aggregations_total_precipitation(silver_df):
    """Total precipitation should sum all hourly values for the day."""
    gold = _build_daily_aggregations(silver_df)
    day1 = gold[gold["date"] == date(2026, 5, 28)].iloc[0]

    assert day1["total_precipitation"] == pytest.approx(4.0)  # 4 hours * 1mm


def test_build_daily_aggregations_precipitation_hours(silver_df):
    """precipitation_hours should count hours with > 0.1mm."""
    gold = _build_daily_aggregations(silver_df)
    day1 = gold[gold["date"] == date(2026, 5, 28)].iloc[0]

    assert day1["precipitation_hours"] == 4


def test_build_daily_aggregations_hourly_records_used(silver_df):
    """hourly_records_used should equal 24 for complete days."""
    gold = _build_daily_aggregations(silver_df)
    assert (gold["hourly_records_used"] == 24).all()


def test_build_daily_aggregations_data_completeness(silver_df):
    """data_completeness_pct should be 100.0 for full days."""
    gold = _build_daily_aggregations(silver_df)
    assert (gold["data_completeness_pct"] == 100.0).all()


def test_build_daily_aggregations_dominant_condition_day2(silver_df):
    """Day 2 with avg wind 45 km/h and no rain should be 'Windy'."""
    gold = _build_daily_aggregations(silver_df)
    day2 = gold[gold["date"] == date(2026, 5, 29)].iloc[0]

    assert day2["dominant_condition"] == "Windy"


def test_build_daily_aggregations_max_wind(silver_df):
    """max_wind_speed should reflect the peak hourly value."""
    gold = _build_daily_aggregations(silver_df)
    day2 = gold[gold["date"] == date(2026, 5, 29)].iloc[0]

    assert day2["max_wind_speed"] == 45.0