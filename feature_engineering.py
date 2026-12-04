
import json
import math
import logging
from pathlib import Path

import pandas as pd


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = (
    BASE_DIR
    / "data"
    / "raw"
    / "almrrc2021-data-training"
    / "model_build_inputs"
)

OUTPUT_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "route_features.csv"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------
# HELPER FUNCTIONS
# ---------------------------------------------------------

def load_json(filename):
    path = DATA_DIR / filename

    logger.info("Loading %s", filename)

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def valid_number(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


# ---------------------------------------------------------
# ROUTE FEATURE ENGINEERING
# ---------------------------------------------------------

def build_route_features():

    route_data = load_json("route_data.json")
    package_data = load_json("package_data.json")
    invalid_scores = load_json("invalid_sequence_scores.json")

    logger.info("Starting route-level feature extraction")

    route_ids = set(route_data)
    package_ids = set(package_data)
    score_ids = set(invalid_scores)

    if route_ids != package_ids:
        raise ValueError(
            "Route IDs in route_data.json and package_data.json do not match"
        )

    if route_ids != score_ids:
        raise ValueError(
            "Route IDs in route_data.json and invalid_sequence_scores.json do not match"
        )

    records = []

    for index, (route_id, route) in enumerate(route_data.items(), start=1):

        route_packages = package_data[route_id]

        stops = route.get("stops", {})

        stop_count = len(stops)

        package_count = 0
        service_times = []
        package_volumes = []

        delivered_count = 0
        attempted_count = 0
        rejected_count = 0

        packages_with_dimensions = 0

        # -------------------------------------------------
        # AGGREGATE PACKAGE INFORMATION
        # -------------------------------------------------

        for stop_id, packages in route_packages.items():

            for package_id, package in packages.items():

                package_count += 1

                service_time = package.get(
                    "planned_service_time_seconds"
                )

                if valid_number(service_time):
                    service_times.append(float(service_time))

                status = package.get("scan_status", "Unknown")

                if status == "DELIVERED":
                    delivered_count += 1
                elif status == "DELIVERY_ATTEMPTED":
                    attempted_count += 1
                elif status == "REJECTED":
                    rejected_count += 1

                dimensions = package.get("dimensions", {})

                depth = dimensions.get("depth_cm")
                height = dimensions.get("height_cm")
                width = dimensions.get("width_cm")

                if all(
                    valid_number(value) and value >= 0
                    for value in (depth, height, width)
                ):
                    volume = float(depth) * float(height) * float(width)
                    package_volumes.append(volume)
                    packages_with_dimensions += 1

        # -------------------------------------------------
        # ROUTE-LEVEL CALCULATIONS
        # -------------------------------------------------

        total_service_time = sum(service_times)

        avg_service_time = (
            total_service_time / len(service_times)
            if service_times else 0
        )

        total_package_volume = sum(package_volumes)

        avg_package_volume = (
            total_package_volume / len(package_volumes)
            if package_volumes else 0
        )

        packages_per_stop = (
            package_count / stop_count
            if stop_count else 0
        )

        executor_capacity = route.get("executor_capacity_cm3")

        if not valid_number(executor_capacity) or executor_capacity <= 0:
            executor_capacity = None

        capacity_utilization = (
            total_package_volume / executor_capacity
            if executor_capacity is not None
            else None
        )

        dimension_coverage_pct = (
            packages_with_dimensions / package_count * 100
            if package_count else 0
        )

        delivered_pct = (
            delivered_count / package_count * 100
            if package_count else 0
        )

        # -------------------------------------------------
        # BUILD OUTPUT RECORD
        # -------------------------------------------------

        records.append({

            # Descriptive metadata
            "route_id": route_id,
            "station_code": route.get("station_code"),
            "route_date": route.get("date_YYYY_MM_DD"),
            "route_score": route.get("route_score"),

            # Core clustering features
            "stop_count": stop_count,
            "package_count": package_count,
            "packages_per_stop": packages_per_stop,

            "total_service_time_seconds": total_service_time,
            "avg_service_time_seconds": avg_service_time,

            "total_package_volume_cm3": total_package_volume,
            "avg_package_volume_cm3": avg_package_volume,

            "executor_capacity_cm3": executor_capacity,
            "capacity_utilization": capacity_utilization,

            # Data quality and operational indicators
            "dimension_coverage_pct": dimension_coverage_pct,
            "delivered_count": delivered_count,
            "attempted_count": attempted_count,
            "rejected_count": rejected_count,
            "delivered_pct": delivered_pct,

            # Post-clustering evaluation indicator
            "invalid_sequence_score": invalid_scores[route_id]

        })

        if index % 500 == 0:
            logger.info("Processed %s routes", index)

    # -----------------------------------------------------
    # CREATE AND SAVE DATAFRAME
    # -----------------------------------------------------

    df = pd.DataFrame(records)

    df.to_csv(OUTPUT_FILE, index=False)

    logger.info("=" * 60)
    logger.info("FEATURE ENGINEERING COMPLETED")
    logger.info("Routes processed: %s", len(df))
    logger.info("Features generated: %s", len(df.columns))
    logger.info("Output file: %s", OUTPUT_FILE)
    logger.info("=" * 60)

    print("\nFEATURE DATASET SUMMARY")
    print("-" * 60)

    print("Rows:", len(df))
    print("Columns:", len(df.columns))

    print("\nColumn names:")
    print(df.columns.tolist())

    print("\nFirst 5 records:")
    print(df.head().to_string(index=False))

    print("\nMissing values:")
    print(df.isnull().sum().to_string())

    print("\nDescriptive statistics:")
    print(
        df.select_dtypes(include="number")
        .describe()
        .round(2)
        .to_string()
    )

    print("\nSaved to:")
    print(OUTPUT_FILE)


if __name__ == "__main__":
    build_route_features()
