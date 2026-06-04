from pathlib import Path

# ======================
# PROJECT PATHS
# ======================

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data"
BRONZE_PATH = DATA_PATH / "bronze"
SILVER_PATH = DATA_PATH / "silver"
GOLD_PATH   = DATA_PATH / "gold"

# ======================
# OPEN-METEO API
# ======================

BASE_URL = "https://api.open-meteo.com/v1/forecast"

# TimeZone
TIMEZONE = "Europe/Paris"
# Historical number of days
PAST_DAYS = 7

# Variable selection
HOURLY_VARIABLES = [
    "temperature_2m",
    "precipitation",
    "wind_speed_10m",
]

# ======================
# LOCATIONS
# ======================
# Designed for multi-city scaling.

LOCATIONS: dict[str, dict] = {
    "lorient": {
        "latitude":  47.7482,
        "longitude": -3.3702,
        "timezone":  "Europe/Paris",
    },
    "paris": {
        "latitude":  48.8534,
        "longitude":  2.3488,
        "timezone":  "Europe/Paris",
    },
}