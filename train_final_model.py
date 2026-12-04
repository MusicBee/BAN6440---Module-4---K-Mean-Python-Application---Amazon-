
import logging
from pathlib import Path

import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_FILE = PROCESSED_DIR / "clustering_features_scaled.csv"
ORIGINAL_FILE = PROCESSED_DIR / "route_features.csv"

MODEL_FILE = MODEL_DIR / "kmeans_model.pkl"
ASSIGNMENT_FILE = OUTPUT_DIR / "route_cluster_assignments.csv"
PROFILE_FILE = OUTPUT_DIR / "cluster_profiles.csv"
SIZE_PLOT = OUTPUT_DIR / "cluster_distribution.png"

OPTIMAL_K = 2
RANDOM_STATE = 42

FEATURES = [
    "stop_count",
    "package_count",
    "packages_per_stop",
    "total_service_time_seconds",
    "avg_package_volume_cm3",
    "capacity_utilization"
]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------
# TRAIN FINAL MODEL
# ---------------------------------------------------------

def train_final_model():

    logger.info("Loading scaled clustering data")

    scaled_df = pd.read_csv(FEATURE_FILE)

    logger.info("Loading original route features")

    original_df = pd.read_csv(ORIGINAL_FILE)

    X = scaled_df[FEATURES]

    if scaled_df["route_id"].duplicated().any():
        raise ValueError("Duplicate route IDs in scaled dataset")

    if original_df["route_id"].duplicated().any():
        raise ValueError("Duplicate route IDs in original dataset")

    if set(scaled_df["route_id"]) != set(original_df["route_id"]):
        raise ValueError("Route IDs do not match between datasets")

    # -----------------------------------------------------
    # K-MEANS TRAINING
    # -----------------------------------------------------

    logger.info("Training final K-Means model with K = %s", OPTIMAL_K)

    model = KMeans(
        n_clusters=OPTIMAL_K,
        random_state=RANDOM_STATE,
        n_init=50,
        max_iter=500
    )

    labels = model.fit_predict(X)

    # -----------------------------------------------------
    # MODEL EVALUATION
    # -----------------------------------------------------

    silhouette = silhouette_score(
        X,
        labels,
        sample_size=min(2000, len(X)),
        random_state=RANDOM_STATE
    )

    logger.info("Final silhouette score: %.4f", silhouette)

    # -----------------------------------------------------
    # SAVE MODEL
    # -----------------------------------------------------

    joblib.dump(model, MODEL_FILE)

    # -----------------------------------------------------
    # ASSIGN CLUSTERS TO ORIGINAL ROUTES
    # -----------------------------------------------------

    assignments = pd.DataFrame({
        "route_id": scaled_df["route_id"],
        "cluster": labels
    })

    results = original_df.merge(
        assignments,
        on="route_id",
        how="inner",
        validate="one_to_one"
    )

    results.to_csv(ASSIGNMENT_FILE, index=False)

    # -----------------------------------------------------
    # CLUSTER PROFILES
    # -----------------------------------------------------

    profile_columns = [
        "stop_count",
        "package_count",
        "packages_per_stop",
        "total_service_time_seconds",
        "avg_service_time_seconds",
        "total_package_volume_cm3",
        "avg_package_volume_cm3",
        "executor_capacity_cm3",
        "capacity_utilization",
        "delivered_pct",
        "invalid_sequence_score"
    ]

    profiles = results.groupby("cluster")[
        profile_columns
    ].mean().round(2)

    profiles.insert(
        0,
        "route_count",
        results.groupby("cluster").size()
    )

    profiles.to_csv(PROFILE_FILE)

    # -----------------------------------------------------
    # CLUSTER DISTRIBUTION
    # -----------------------------------------------------

    cluster_counts = results["cluster"].value_counts().sort_index()

    cluster_percentages = (
        cluster_counts / len(results) * 100
    ).round(2)

    distribution = pd.DataFrame({
        "route_count": cluster_counts,
        "percentage": cluster_percentages
    })

    # -----------------------------------------------------
    # ROUTE SCORE DISTRIBUTION
    # -----------------------------------------------------

    score_distribution = pd.crosstab(
        results["cluster"],
        results["route_score"],
        normalize="index"
    ).mul(100).round(2)

    # -----------------------------------------------------
    # STATION DISTRIBUTION
    # -----------------------------------------------------

    station_distribution = pd.crosstab(
        results["cluster"],
        results["station_code"]
    )

    # -----------------------------------------------------
    # SAVE DISTRIBUTION CHART
    # -----------------------------------------------------

    plt.figure(figsize=(8, 5))

    cluster_counts.plot(
        kind="bar",
        rot=0
    )

    plt.title("Amazon Delivery Route Cluster Distribution")
    plt.xlabel("Cluster")
    plt.ylabel("Number of Routes")
    plt.tight_layout()
    plt.savefig(SIZE_PLOT, dpi=300)
    plt.show()

    # -----------------------------------------------------
    # PRINT RESULTS
    # -----------------------------------------------------

    print("\n" + "=" * 70)
    print("FINAL K-MEANS MODEL RESULTS")
    print("=" * 70)

    print("Number of routes:", len(results))
    print("Number of clusters:", OPTIMAL_K)
    print("Silhouette score:", round(silhouette, 4))

    print("\nCLUSTER DISTRIBUTION")
    print(distribution.to_string())

    print("\nCLUSTER OPERATIONAL PROFILES")
    print(profiles.to_string())

    print("\nROUTE SCORE DISTRIBUTION (%)")
    print(score_distribution.to_string())

    print("\nSTATION DISTRIBUTION")
    print(station_distribution.to_string())

    print("\nGENERATED FILES")
    print("Model:", MODEL_FILE)
    print("Assignments:", ASSIGNMENT_FILE)
    print("Profiles:", PROFILE_FILE)
    print("Distribution chart:", SIZE_PLOT)

    logger.info("Final K-Means model training completed")


if __name__ == "__main__":
    train_final_model()
