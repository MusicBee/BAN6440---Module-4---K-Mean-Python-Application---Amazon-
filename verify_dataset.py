
import json
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent

# Training dataset directory
DATA_DIR = (
    BASE_DIR
    / "data"
    / "raw"
    / "almrrc2021-data-training"
    / "model_build_inputs"
)

# Files required for the initial analysis
REQUIRED_FILES = [
    "route_data.json",
    "package_data.json",
    "travel_times.json",
    "actual_sequences.json",
    "invalid_sequence_scores.json"
]


def verify_dataset():

    print("=" * 70)
    print("AMAZON LAST-MILE DATASET VERIFICATION")
    print("=" * 70)

    print(f"\nDataset directory: {DATA_DIR}")

    if not DATA_DIR.exists():

        print("\nERROR: Training dataset directory not found.")
        return

    for filename in REQUIRED_FILES:

        file_path = DATA_DIR / filename

        print("\n" + "-" * 60)

        print(f"File: {filename}")

        if not file_path.exists():

            print("STATUS: MISSING")
            continue

        print("STATUS: FOUND")

        print(
            f"Size: {file_path.stat().st_size / (1024 * 1024):.2f} MB"
        )

        try:

            with open(
                file_path,
                "r",
                encoding="utf-8"
            ) as file:

                data = json.load(file)

            print("JSON VALID: YES")

            print("Data type:", type(data).__name__)

            if isinstance(data, dict):

                print("Number of records:", len(data))

                print("First 5 keys:", list(data.keys())[:5])

                if data:

                    first_key = next(iter(data))

                    print("\nFirst record key:", first_key)

                    print("First record sample:")

                    print(
                        json.dumps(
                            data[first_key],
                            indent=2
                        )[:1500]
                    )

            elif isinstance(data, list):

                print("Number of records:", len(data))

                if data:

                    print(
                        json.dumps(
                            data[0],
                            indent=2
                        )[:1500]
                    )

        except Exception as error:

            print("JSON VALID: NO")
            print("ERROR:", str(error))


if __name__ == "__main__":

    verify_dataset()
