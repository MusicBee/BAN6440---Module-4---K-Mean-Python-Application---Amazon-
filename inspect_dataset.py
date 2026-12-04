
import json
import gc
import math
from pathlib import Path
from collections import Counter
from statistics import mean

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = (
    BASE_DIR
    / "data"
    / "raw"
    / "almrrc2021-data-training"
    / "model_build_inputs"
)


def load_json(filename):
    path = DATA_DIR / filename

    print(f"\n{'=' * 70}")
    print(f"INSPECTING: {filename}")
    print(f"{'=' * 70}")

    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)

    print("Total records:", len(data))

    first_key = next(iter(data))
    print("First route ID:", first_key)
    print("\nFirst record structure:")
    print(json.dumps(data[first_key], indent=2)[:2500])

    return data


def inspect_routes():
    data = load_json("route_data.json")

    stop_counts = []
    stations = Counter()
    route_scores = Counter()
    capacities = []

    for route in data.values():
        stops = route.get("stops", {})

        stop_counts.append(len(stops))
        stations[route.get("station_code", "Unknown")] += 1
        route_scores[route.get("route_score", "Unknown")] += 1

        capacity = route.get("executor_capacity_cm3")
        if isinstance(capacity, (int, float)):
            capacities.append(capacity)

    print("\nROUTE STATISTICS")
    print("Total routes:", len(data))
    print("Average stops per route:", round(mean(stop_counts), 2))
    print("Minimum stops:", min(stop_counts))
    print("Maximum stops:", max(stop_counts))
    print("Stations:", dict(stations))
    print("Route score distribution:", dict(route_scores))

    if capacities:
        print("Average executor capacity:", round(mean(capacities), 2))

    del data
    gc.collect()


def inspect_packages():
    data = load_json("package_data.json")

    package_counts = []
    service_times = []
    scan_statuses = Counter()
    missing_time_windows = 0
    total_packages = 0

    for route in data.values():
        route_package_count = 0

        for stop_packages in route.values():
            for package in stop_packages.values():
                total_packages += 1
                route_package_count += 1

                service_time = package.get(
                    "planned_service_time_seconds"
                )

                if isinstance(service_time, (int, float)):
                    if math.isfinite(service_time):
                        service_times.append(service_time)

                scan_statuses[
                    package.get("scan_status", "Unknown")
                ] += 1

                window = package.get("time_window", {})
                start = window.get("start_time_utc")
                end = window.get("end_time_utc")

                if not isinstance(start, str) or not isinstance(end, str):
                    missing_time_windows += 1

        package_counts.append(route_package_count)

    print("\nPACKAGE STATISTICS")
    print("Total routes:", len(data))
    print("Total packages:", total_packages)
    print("Average packages per route:", round(mean(package_counts), 2))
    print("Minimum packages per route:", min(package_counts))
    print("Maximum packages per route:", max(package_counts))
    print("Average planned service time (seconds):",
          round(mean(service_times), 2))
    print("Scan status distribution:", dict(scan_statuses))
    print("Packages with missing/incomplete time windows:",
          missing_time_windows)

    del data
    gc.collect()


def inspect_sequences():
    data = load_json("actual_sequences.json")

    sequence_lengths = []
    invalid_sequences = 0

    for route in data.values():
        actual = route.get("actual", {})
        sequence_lengths.append(len(actual))

        values = list(actual.values())

        if len(values) != len(set(values)):
            invalid_sequences += 1

    print("\nACTUAL SEQUENCE STATISTICS")
    print("Average stops per sequence:",
          round(mean(sequence_lengths), 2))
    print("Minimum sequence length:", min(sequence_lengths))
    print("Maximum sequence length:", max(sequence_lengths))
    print("Sequences with duplicate positions:", invalid_sequences)

    del data
    gc.collect()


def inspect_invalid_scores():
    data = load_json("invalid_sequence_scores.json")

    scores = [
        value for value in data.values()
        if isinstance(value, (int, float))
        and math.isfinite(value)
    ]

    print("\nINVALID SEQUENCE SCORE STATISTICS")
    print("Valid scores:", len(scores))

    if scores:
        print("Minimum score:", round(min(scores), 4))
        print("Maximum score:", round(max(scores), 4))
        print("Average score:", round(mean(scores), 4))

    del data
    gc.collect()


if __name__ == "__main__":
    inspect_routes()
    inspect_packages()
    inspect_sequences()
    inspect_invalid_scores()

    print("\n" + "=" * 70)
    print("DATASET STRUCTURE INSPECTION COMPLETED")
    print("=" * 70)
