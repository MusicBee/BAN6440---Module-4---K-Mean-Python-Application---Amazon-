
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "route_features.csv"
)

OUTPUT_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "clustering_features_scaled.csv"
SCALER_FILE = MODEL_DIR / "standard_scaler.pkl"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------
# SELECTED CLUSTERING FEATURES
# ---------------------------------------------------------

FEATURES = [
    "stop_count",
    "package_count",
    "packages_per_stop",
    "total_service_time_seconds",
    "avg_package_volume_cm3",
    "capacity_utilization"
]


# ---------------------------------------------------------
# DATA PREPARATION
# ---------------------------------------------------------

def prepare_clustering_data():

    logger.info("Loading route feature dataset")

    df = pd.read_csv(INPUT_FILE)

    logger.info("Routes loaded: %s", len(df))

    # Keep route IDs for later interpretation
    route_ids = df["route_id"].copy()

    # Select clustering variables
    X = df[FEATURES].copy()

    # Check missing values
    if X.isnull().any().any():
        raise ValueError(
            "Missing values detected in clustering features"
        )

    # Check infinite values
    if not np.isfinite(X.to_numpy()).all():
        raise ValueError(
            "Infinite values detected in clustering features"
        )

    # -----------------------------------------------------
    # LOG TRANSFORMATION
    # -----------------------------------------------------

    logger.info(
        "Applying log1p transformation to packages_per_stop"
    )

    if (X["packages_per_stop"] < 0).any():
        raise ValueError(
            "Negative packages_per_stop values detected"
        )

    X["packages_per_stop"] = np.log1p(
        X["packages_per_stop"]
    )

    # -----------------------------------------------------
    # STANDARDISATION
    # -----------------------------------------------------

    logger.info("Applying StandardScaler")

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    scaled_df = pd.DataFrame(
        X_scaled,
        columns=FEATURES
    )

    # Preserve route ID
    scaled_df.insert(
        0,
        "route_id",
        route_ids.values
    )

    # -----------------------------------------------------
    # SAVE OUTPUTS
    # -----------------------------------------------------

    scaled_df.to_csv(OUTPUT_FILE, index=False)

    joblib.dump(scaler, SCALER_FILE)

    logger.info("Scaled dataset saved: %s", OUTPUT_FILE)
    logger.info("Scaler saved: %s", SCALER_FILE)

    # -----------------------------------------------------
    # VALIDATION
    # -----------------------------------------------------

    print("\n" + "=" * 70)
    print("CLUSTERING DATA PREPARATION SUMMARY")
    print("=" * 70)

    print("Total routes:", len(scaled_df))
    print("Selected features:", len(FEATURES))

    print("\nFeatures used:")
    for feature in FEATURES:
        print("-", feature)

    print("\nStandardised feature means:")
    print(
        scaled_df[FEATURES]
        .mean()
        .round(4)
        .to_string()
    )

    print("\nStandardised feature standard deviations:")
    print(
        scaled_df[FEATURES]
        .std(ddof=0)
        .round(4)
        .to_string()
    )

    print("\nMissing values:")
    print(scaled_df.isnull().sum().to_string())

    print("\nFirst 5 scaled records:")
    print(scaled_df.head().to_string(index=False))

    print("\nOutput file:")
    print(OUTPUT_FILE)

    print("\nScaler file:")
    print(SCALER_FILE)

    print("\nCLUSTERING DATA PREPARATION COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    prepare_clustering_data()
