# Weather Data Pipeline — Open-Meteo API
## Bronze / Silver / Gold · Medallion Architecture

![Pipeline Overview](img/pipeline_overview.png)
A reproducible local data pipeline ingesting hourly weather data from the [Open-Meteo API](https://open-meteo.com/) for multiple French cities, structured across three layers: Bronze, Silver, and Gold.

> **Architecture note:** This pipeline is designed as a **7-day rolling window** — each run overwrites Silver and Gold with the latest available data. This keeps the solution simple and focused on the task at hand.
>
> In a production context, Silver would accumulate the full historical data, and Gold would run a SQL/pandas query to extract only the last 7 days — separating storage from aggregation logic. Pipeline could also be scheduled either daily (1 day of data) or weekly (7 days) depending on operational needs and cost constraints.

---

## Project Structure

```
fc_lorient_data_engineer/
├── src/
│   ├── config.py               # Paths, API config, locations registry
│   ├── ingest.py               # Bronze — API ingestion
│   ├── transform_silver.py     # Silver — cleaning & standardisation
│   ├── transform_gold.py       # Gold — daily aggregations
│   └── quality_checks.py       # Data quality checks across all layers
├── notebooks/
│   └── eda.ipynb               # Exploratory Data Analysis
├── tests/
│   ├── test_ingest.py
│   ├── test_transform_silver.py
│   └── test_transform_gold.py
├── img/
│   ├── pipeline_overview.png
│   ├── powerBI_screen.png
├── data/
│   ├── bronze/
│   │   ├── lorient/            # Raw JSON files per location
│   │   └── paris/
│   ├── silver/
│   │   ├── lorient/            # Cleaned Parquet per location
│   │   └── paris/
│   └── gold/
│       ├── daily_summary.parquet   # Unified daily aggregations (all locations)
│       └── data_quality_report.json
├── run_pipeline.py             # Pipeline entrypoint
├── requirements.txt
├── Dashboard_meteo_api.pbix    # Dashboard Power BI - Bonus
├── Technical Task Instructions.pdf
└── README.md

```
powerBI_screen
---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the full pipeline (all locations)
python run_pipeline.py

# 3. Run for a specific location
python run_pipeline.py --location lorient

# 4. Run for multiple locations
python run_pipeline.py --location lorient paris

# 5. Run tests
python -m pytest tests/ -v

# 6. Open EDA notebook (VS Code recommended)
# Open notebooks/eda.ipynb in VS Code with the Jupyter extension
# Or: pip install notebook && jupyter notebook notebooks/eda.ipynb
```

---

## Pipeline Architecture

### Bronze — Raw Ingestion
Fetches hourly weather data from the Open-Meteo `/v1/forecast` endpoint and persists the raw JSON response untouched.

**Design decisions:**
- Each run produces a timestamped file: `open_meteo_{location}_raw_{timestamp}.json`
- The raw response is wrapped in a metadata envelope (source, coordinates, extraction timestamp, MD5 hash) for traceability
- **Idempotent**: if a Bronze file already exists for today, the API call is skipped — no redundant requests
- **Retry with exponential backoff**: up to 3 attempts (2s → 4s → 8s) on transient errors (timeout, 5xx). Fails fast on 4xx client errors
- **Schema validation**: checks that all expected variables are present in the response before saving — if Open-Meteo renames a field, the pipeline fails clearly rather than silently downstream

### Silver — Cleaning & Standardisation
Loads the latest Bronze file, applies all cleaning steps, and persists a clean Parquet file per location.

**Cleaning steps applied:**
- Datetime parsed and localised to `Europe/Paris` (CEST-aware, DST handled)
- Numeric columns coerced with `errors="coerce"` — unparseable values become NaN rather than raising
- Duplicate timestamps removed (keep first)
- Isolated nulls (≤ 1 consecutive hour) imputed via forward/back fill — larger gaps remain NaN intentionally and surface in quality checks
- Negative precipitation and wind speed clamped to 0 (physically impossible values)
- Derived columns added: `date`, `hour`, `day_of_week`

A `CleaningReport` dataclass tracks all mutations (duplicates removed, nulls imputed, values clamped) and logs a summary at the end of each run.

**Note on Silver design:** each run **overwrites** the Silver file for a location. This pipeline is designed to always reflect the latest 7-day rolling window, not to accumulate historical data. See "Production Considerations" below for how this would change at scale.

### Gold — Daily Aggregations
Loads Silver data for all requested locations, combines them, and produces a **single unified Parquet file** with a `location_key` column — ready for direct consumption in PowerBI or EDA notebooks.

**Fields produced per day per location:**

| Field | Description |
|---|---|
| `location_key` | City identifier |
| `date` | Calendar date |
| `average_temperature` | Mean hourly temperature (°C) |
| `minimum_temperature` | Daily minimum (°C) |
| `maximum_temperature` | Daily maximum (°C) |
| `total_precipitation` | Sum of hourly precipitation (mm) |
| `average_wind_speed` | Mean wind speed (km/h) |
| `max_wind_speed` | Peak wind speed (km/h) |
| `precipitation_hours` | Hours with > 0.1mm rainfall |
| `dominant_condition` | Daily weather label (Clear / Showery / Rainy / Windy) |
| `data_completeness_pct` | % of expected 24 hourly records present |

The `dominant_condition` field applies rules in priority order: Rainy (> 5mm) → Showery (> 0.5mm) → Windy (avg > 40 km/h) → Clear.

The `precipitation_hours` field is more actionable than total precipitation alone — it answers "how many hours was it actually raining?" rather than just "how much fell?".

---

## Data Quality Checks

Quality checks run automatically at the end of every pipeline execution and produce `data/gold/data_quality_report.json`.

Three severity levels:
- `PASS` — check passed
- `WARNING` — anomaly detected, pipeline continues
- `FAIL` — critical issue, pipeline halts with a non-zero exit code

**Checks performed:**

| Layer | Check |
|---|---|
| Silver (per location) | Required columns present |
| Silver | Datetime validity |
| Silver | No duplicate timestamps |
| Silver | Numeric types |
| Silver | Temperature in [−30, 50]°C |
| Silver | Row count in expected range (168–192) |
| Silver | Null rate < 5% per column |
| Silver | No negative precipitation or wind speed |
| Gold | Required columns present |
| Gold | Temperature range |
| Gold | Daily completeness (≥ 20/24 records) |
| Gold | All expected locations present |
| Gold | No negative values |
| Lineage | Silver row count ≤ Bronze row count per location |

**On clean API data:** all cleaning operations (imputation, clamping, dedup) are no-ops but still run and log — the pipeline behaves identically whether data is clean or dirty.

---

## API Reference

- Endpoint: `GET https://api.open-meteo.com/v1/forecast`
- Parameters: `latitude`, `longitude`, `hourly`, `timezone`, `past_days=7`, `forecast_days=1`
- No authentication required for non-commercial use
- Licence: [CC BY 4.0](https://open-meteo.com/en/licence)

> **Note on row counts:** `past_days=7` + `forecast_days=1` returns 8 days of data (7 past days + the current day). 

---

## Locations

Configured in `src/config.py`. Currently includes:

| Key | City |
|---|---|
| `lorient` | Lorient (47.7482°N, −3.3702°E) |
| `paris` | Paris (48.8566°N, 2.3522°E) |

Adding a new location requires only a new entry in the `LOCATIONS` dict — no other code changes needed.
Note: No .env file has been added to the project, as no API keys or secrets are currently required for the application to operate.
---

## Tests

40 unit tests covering ingestion, Silver transformation, and Gold aggregation.

```bash
python -m pytest tests/ -v
```

**Test approach:**
- API calls are fully mocked — no network dependency
- Each transformation function tested in isolation with hand-crafted DataFrames
- Edge cases covered: isolated nulls vs. large gaps, negative value clamping, duplicate timestamps, retry behaviour, fail-fast on 4xx errors

---

## PowerBI Dashboard - BONUS

![Dashboard Screen](img/powerBI_screen.png)

The Gold layer (`data/gold/daily_summary.parquet`) is loaded directly into PowerBI via **Power Query** using its local path:

```
data/gold/daily_summary.parquet
```

In a cloud setup, this would be replaced by a direct connector to the storage layer (Azure Data Lake, S3, etc.) without any local path dependency.

**Dashboard features:**
- **Location slicer** — filters all visuals by city (`lorient`, `paris`, etc.). Designed from the start for multi-location support, which is why `location_key` is a first-class column in the Gold table. In a more advanced setup, this could be extended with region, department, and city hierarchies.
- **Specific Day slicer** — filters to a single day across all visuals
- **Last 7 Days strip** — one weather icon per day showing the dominant condition at a glance
- **KPI cards** — Min Temperature, Max Temperature, Max Wind Speed for the selected period
- **Daily Temperature Range (°C)** — line chart with Min / Mean / Max temperature over 7 days
- **Daily Total Precipitation (mm)** — bar chart with daily totals
- **Daily Average Wind Speed (km/h)** — bar chart showing wind evolution over the period

---

## Production Considerations

This pipeline is intentionally simple and local. In a production context, the following would be added:

**Storage & architecture**
- Bronze in **Delta Lake** format for time-travel, ACID transactions, and schema enforcement
- Silver and Gold in **append mode** with deduplication on `(location_key, date)` to accumulate historical data rather than overwriting
- **Schema evolution detection** — alert if Open-Meteo adds or renames fields

**Orchestration & monitoring**
- Scheduled daily runs via **Airflow** or **Prefect** (e.g. 06:00 UTC)
- **Slack alerts** on FAIL quality checks via webhook
- Structured logging to a centralised log management platform

**Data quality**
- **Great Expectations** or **Soda** for versioned, contract-based data quality
- Automated anomaly detection on metric drift (e.g. temperature outside seasonal norms)

---

## AI Usage

**Tool used:** Claude AI (Anthropic)

**What AI helped with:**

- **Docstrings and function design** — I prompted Claude to maximise inline documentation so that anyone discovering the project can understand it without needing to ask, and to optimise functions for performance while removing unnecessary lines of code.
- **EDA visualisations** — I described to Claude the chart I wanted (shape, format, axes) along with the available DataFrames and columns, and Claude generated the matplotlib code accordingly.

**How I validated the result:**
- Ran the full pipeline end-to-end: 29/29 quality checks passed
- Ran the full test suite: 40/40 tests passed
- Reviewed all generated code, adjusted logic where needed, and verified outputs manually

---

## Data Sources

- [Open-Meteo Forecast API](https://open-meteo.com/en/docs) — `/v1/forecast` endpoint, hourly variables, `past_days`, timezone handling
- [Open-Meteo Homepage](https://open-meteo.com/) — free JSON API, no authentication required for non-commercial use
- [Licence](https://open-meteo.com/en/licence) — CC BY 4.0
- [Fair Usage / Pricing](https://open-meteo.com/en/pricing) — usage limits and commercial terms
