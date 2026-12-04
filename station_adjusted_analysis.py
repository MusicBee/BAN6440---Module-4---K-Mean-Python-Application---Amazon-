
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from scipy.stats import chi2_contingency


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

PROCESSED_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_DIR = BASE_DIR / "models"

ORIGINAL_FILE = PROCESSED_DIR / "route_features.csv"
BASELINE_FILE = OUTPUT_DIR / "route_cluster_assignments.csv"

OUTPUT_FILE = OUTPUT_DIR / "station_adjusted_assignments.csv"
PROFILE_FILE = OUTPUT_DIR / "station_adjusted_profiles.csv"
MODEL_FILE = MODEL_DIR / "station_adjusted_kmeans.pkl"

FEATURES = [
    "stop_count",
    "package_count",
    "packages_per_stop",
    "total_service_time_seconds",
    "avg_package_volume_cm3",
    "capacity_utilization"
]

RANDOM_STATE = 42
K = 2
SAMPLE_SIZE = 2000

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------
# CRAMER'S V
# ---------------------------------------------------------

def calculate_cramers_v(data):

    table = pd.crosstab(
        data["station_code"],
        data["cluster"]
    )

    chi2, p_value, dof, expected = chi2_contingency(table)

    n = table.to_numpy().sum()

    rows, columns = table.shape

    cramers_v = np.sqrt(
        chi2 / (n * min(rows - 1, columns - 1))
    )

    return chi2, p_value, dof, cramers_v


# ---------------------------------------------------------
# STATION-ADJUSTED CLUSTERING
# ---------------------------------------------------------

def run_analysis():

    logger.info("Loading original route features")

    df = pd.read_csv(ORIGINAL_FILE)

    baseline = pd.read_csv(BASELINE_FILE)

    if df["route_id"].duplicated().any():
        raise ValueError("Duplicate route IDs detected")

    if baseline["route_id"].duplicated().any():
        raise ValueError("Duplicate baseline route IDs detected")

    if set(df["route_id"]) != set(baseline["route_id"]):
        raise ValueError("Route IDs do not match")

    # -----------------------------------------------------
    # APPLY SAME LOG TRANSFORMATION AS BASELINE MODEL
    # -----------------------------------------------------

    X = df[FEATURES].copy()

    X["packages_per_stop"] = np.log1p(
        X["packages_per_stop"]
    )

    # -----------------------------------------------------
    # STANDARDISE WITHIN EACH STATION
    # -----------------------------------------------------

    logger.info("Standardising features within each station")

    def standardise_group(series):

        std = series.std(ddof=0)

        if std == 0 or not np.isfinite(std):
            return pd.Series(0.0, index=series.index)

        return (series - series.mean()) / std

    X_adjusted = X.groupby(
        df["station_code"]
    ).transform(standardise_group)

    if not np.isfinite(X_adjusted.to_numpy()).all():
        raise ValueError("Invalid values after station adjustment")

    # -----------------------------------------------------
    # TRAIN STATION-ADJUSTED MODEL
    # -----------------------------------------------------

    logger.info("Training station-adjusted K-Means")

    model = KMeans(
        n_clusters=K,
        random_state=RANDOM_STATE,
        n_init=50,
        max_iter=500
    )

    labels = model.fit_predict(X_adjusted)

    joblib.dump(model, MODEL_FILE)

    # -----------------------------------------------------
    # CALCULATE SILHOUETTE SCORE
    # -----------------------------------------------------

    adjusted_silhouette = silhouette_score(
        X_adjusted,
        labels,
        sample_size=min(SAMPLE_SIZE, len(X_adjusted)),
        random_state=RANDOM_STATE
    )

    # -----------------------------------------------------
    # MERGE ASSIGNMENTS
    # -----------------------------------------------------

    results = df.copy()

    results["station_adjusted_cluster"] = labels

    results.to_csv(OUTPUT_FILE, index=False)

    # -----------------------------------------------------
    # COMPARE BASELINE AND ADJUSTED MODELS
    # -----------------------------------------------------
    baseline_labels = baseline.set_index(
        "route_id"
    )["cluster"]

    comparison = results[["route_id", "station_code"]].copy()

    comparison["baseline_cluster"] = (
        comparison["route_id"].map(baseline_labels)
    )

    comparison["cluster"] = labels

    # Calculate baseline station association
    baseline_comparison = comparison[
        ["station_code", "baseline_cluster"]
    ].rename(
        columns={"baseline_cluster": "cluster"}
    )

    _, _, _, baseline_v = calculate_cramers_v(
        baseline_comparison
    )

    # Calculate adjusted station association
    adjusted_comparison = comparison[
        ["station_code", "cluster"]
    ]

    chi2, p_value, dof, adjusted_v = calculate_cramers_v(
        adjusted_comparison
    )

    baseline_counts = (
        comparison["baseline_cluster"]
        .value_counts()
        .sort_index()
    )

    adjusted_counts = (
        comparison["cluster"]
        .value_counts()
        .sort_index()
    )

    # -----------------------------------------------------
    # OPERATIONAL PROFILES
    # -----------------------------------------------------

    profile_columns = [
        "stop_count",
        "package_count",
        "packages_per_stop",
        "total_service_time_seconds",
        "avg_service_time_seconds",
        "capacity_utilization",
        "delivered_pct",
        "invalid_sequence_score"
    ]

    profiles = results.groupby(
        "station_adjusted_cluster"
    )[profile_columns].mean().round(2)

    profiles.insert(
        0,
        "route_count",
        results.groupby("station_adjusted_cluster").size()
    )

    profiles.to_csv(PROFILE_FILE)

    # -----------------------------------------------------
    # PRINT RESULTS
    # -----------------------------------------------------

    print("\n" + "=" * 70)
    print("STATION-ADJUSTED CLUSTERING RESULTS")
    print("=" * 70)

    print("\nBASELINE CLUSTER COUNTS")
    print(baseline_counts.to_string())

    print("\nSTATION-ADJUSTED CLUSTER COUNTS")
    print(adjusted_counts.to_string())

    print("\nSILHOUETTE SCORE")
    print("Station-adjusted:", round(adjusted_silhouette, 4))

    print("\nSTATION ASSOCIATION COMPARISON")
    print("Baseline Cramer's V:", round(baseline_v, 4))
    print("Adjusted Cramer's V:", round(adjusted_v, 4))
    print("Adjusted chi-square:", round(chi2, 4))
    print("Adjusted p-value:", p_value)
    print("Degrees of freedom:", dof)

    print("\nSTATION-ADJUSTED OPERATIONAL PROFILES")
    print(profiles.to_string())

    print("\nGENERATED FILES")
    print(OUTPUT_FILE)
    print(PROFILE_FILE)
    print(MODEL_FILE)

    print("\nANALYSIS COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    run_analysis()
