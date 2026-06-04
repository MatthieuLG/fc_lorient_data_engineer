import argparse
import logging
import sys
from datetime import datetime, timezone

from src.config import LOCATIONS
from src.ingest import run_bronze_ingestion
from src.quality_checks import run_quality_checks
from src.transform_gold import run_gold_transformation
from src.transform_silver import run_silver_transformation

logger = logging.getLogger(__name__)


# ======================
# PIPELINE
# ======================


def run_pipeline(location_keys: list[str]) -> None:
    """Run the full Bronze → Silver → Gold pipeline for one or more locations.

    Executes ingestion and Silver transformation per location, then combines
    all locations into a single Gold aggregation and runs quality checks.
    Halts immediately if any step fails.

    Args:
        location_keys: List of location keys from LOCATIONS dict in config.

    Raises:
        ValueError: If any data quality check returns FAIL status.
        Exception: Re-raises any unexpected error after logging it.
    """
    start = datetime.now(timezone.utc)
    logger.info("═" * 55)
    logger.info("  Pipeline starting — %d location(s): %s", len(location_keys), location_keys)
    logger.info("═" * 55)

    # ── Step 1 — Bronze ingestion (per location) ───────────────────────────
    logger.info("── Step 1/4 · Bronze ingestion")
    for location_key in location_keys:
        bronze_path = run_bronze_ingestion(location_key)
        logger.info("   ✓ [%s] %s", location_key, bronze_path.name)

    # ── Step 2 — Silver transformation (per location) ──────────────────────
    logger.info("── Step 2/4 · Silver transformation")
    for location_key in location_keys:
        silver_path = run_silver_transformation(location_key)
        logger.info("   ✓ [%s] %s", location_key, silver_path.name)

    # ── Step 3 — Gold aggregation (all locations combined) ─────────────────
    logger.info("── Step 3/4 · Gold aggregation")
    gold_path = run_gold_transformation(location_keys)
    logger.info("   ✓ %s", gold_path.name)

    # ── Step 4 — Quality checks ────────────────────────────────────────────
    logger.info("── Step 4/4 · Data quality checks")
    report_path = run_quality_checks(location_keys)
    logger.info("   ✓ %s", report_path.name)

    elapsed = (datetime.now(timezone.utc) - start).total_seconds()
    logger.info("═" * 55)
    logger.info("  Pipeline complete ✓  (%.1fs) — %s", elapsed, location_keys)
    logger.info("═" * 55)


# ======================
# ENTRYPOINT
# ======================


def main() -> None:
    """Parse CLI arguments and run the pipeline for one or more locations."""
    parser = argparse.ArgumentParser(
        description="Open-Meteo weather pipeline — Bronze / Silver / Gold.",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--location",
        nargs="+",
        default=list(LOCATIONS.keys()),  # all locations by default
        choices=list(LOCATIONS.keys()),
        help=(
            "One or more location keys to process.\n"
            f"Available: {', '.join(LOCATIONS.keys())}\n"
            "Examples:\n"
            "  python run_pipeline.py --location lorient\n"
            "  python run_pipeline.py --location lorient paris\n"
            "  python run_pipeline.py  (runs all locations)"
        ),
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )

    try:
        run_pipeline(args.location)
    except Exception as e:
        logger.error("Pipeline failed: %s", e)
        sys.exit(1)


if __name__ == "__main__":
    main()