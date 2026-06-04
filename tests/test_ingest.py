import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import requests

from src.config import HOURLY_VARIABLES, LOCATIONS
from src.ingest import (
    _validate_api_response,
    build_request_params,
    fetch_weather_data,
)


# ======================
# FIXTURES
# ======================


@pytest.fixture
def valid_api_response() -> dict:
    """Minimal valid Open-Meteo API response."""
    return {
        "latitude":  47.7482,
        "longitude": -3.3702,
        "hourly": {var: [0.0] * 192 for var in HOURLY_VARIABLES},
    }


# ======================
# build_request_params
# ======================


def test_build_request_params_valid_location():
    """Returns correct params for a known location."""
    params = build_request_params("lorient")

    assert params["latitude"]  == LOCATIONS["lorient"]["latitude"]
    assert params["longitude"] == LOCATIONS["lorient"]["longitude"]
    assert params["timezone"]  == LOCATIONS["lorient"]["timezone"]
    assert params["past_days"] == 7
    assert params["forecast_days"] == 1
    assert "temperature_2m" in params["hourly"]
    assert "precipitation"  in params["hourly"]
    assert "wind_speed_10m" in params["hourly"]


def test_build_request_params_unknown_location():
    """Raises ValueError for an unknown location key."""
    with pytest.raises(ValueError, match="Unknown location"):
        build_request_params("atlantis")


def test_build_request_params_all_locations():
    """Returns valid params for every configured location."""
    for key in LOCATIONS:
        params = build_request_params(key)
        assert params["latitude"]  == LOCATIONS[key]["latitude"]
        assert params["longitude"] == LOCATIONS[key]["longitude"]


# ======================
# _validate_api_response
# ======================


def test_validate_api_response_passes_with_all_variables(valid_api_response):
    """Does not raise when all expected variables are present."""
    _validate_api_response(valid_api_response, "lorient")  # no exception


def test_validate_api_response_fails_on_missing_variable():
    """Raises ValueError when a required variable is missing from the response."""
    incomplete = {"hourly": {"temperature_2m": [], "precipitation": []}}  # missing wind_speed_10m

    with pytest.raises(ValueError, match="missing expected variables"):
        _validate_api_response(incomplete, "lorient")


def test_validate_api_response_fails_on_empty_hourly():
    """Raises ValueError when hourly block is empty."""
    with pytest.raises(ValueError, match="missing expected variables"):
        _validate_api_response({"hourly": {}}, "lorient")


# ======================
# fetch_weather_data
# ======================


def test_fetch_weather_data_returns_json_on_success(valid_api_response):
    """Returns parsed JSON dict when the API responds with 200."""
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = valid_api_response
    mock_response.raise_for_status = MagicMock()

    with patch("src.ingest.requests.get", return_value=mock_response):
        result = fetch_weather_data("lorient")

    assert result == valid_api_response


def test_fetch_weather_data_retries_on_timeout(valid_api_response):
    """Retries on Timeout and succeeds on the second attempt."""
    mock_success = MagicMock()
    mock_success.status_code = 200
    mock_success.json.return_value = valid_api_response
    mock_success.raise_for_status = MagicMock()

    with patch("src.ingest.requests.get", side_effect=[
        requests.Timeout("timeout"),
        mock_success,
    ]), patch("src.ingest.time.sleep"):
        result = fetch_weather_data("lorient")

    assert result == valid_api_response


def test_fetch_weather_data_raises_after_all_retries():
    """Raises HTTPError after exhausting all retry attempts."""
    mock_response = MagicMock()
    mock_response.status_code = 502
    mock_response.raise_for_status.side_effect = requests.HTTPError("502")

    with patch("src.ingest.requests.get", return_value=mock_response), \
         patch("src.ingest.time.sleep"):
        with pytest.raises(requests.HTTPError):
            fetch_weather_data("lorient")


def test_fetch_weather_data_fails_fast_on_4xx():
    """Does not retry on 4xx client errors."""
    mock_response = MagicMock()
    mock_response.status_code = 400
    mock_response.raise_for_status.side_effect = requests.HTTPError("400 Bad Request")

    with patch("src.ingest.requests.get", return_value=mock_response) as mock_get:
        with pytest.raises(requests.HTTPError):
            fetch_weather_data("lorient")

    assert mock_get.call_count == 1  # no retry