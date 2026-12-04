
import logging
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "clustering_features_scaled.csv"
)

OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RESULTS_FILE = OUTPUT_DIR / "cluster_evaluation.csv"
ELBOW_PLOT = OUTPUT_DIR / "elbow_method.png"
SILHOUETTE_PLOT = OUTPUT_DIR / "silhouette_scores.png"

RANDOM_STATE = 42
K_VALUES = range(2, 11)
SILHOUETTE_SAMPLE_SIZE = 2000

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------
# LOAD DATA
# ---------------------------------------------------------

def evaluate_clusters():

    logger.info("Loading scaled clustering dataset")

    df = pd.read_csv(INPUT_FILE)

    # Exclude route_id from clustering
    X = df.drop(columns=["route_id"])

    logger.info("Routes: %s", len(X))
    logger.info("Features: %s", len(X.columns))

    results = []

    # -----------------------------------------------------
    # TEST DIFFERENT VALUES OF K
    # -----------------------------------------------------

    for k in K_VALUES:

        logger.info("Evaluating K = %s", k)

        model = KMeans(
            n_clusters=k,
            random_state=RANDOM_STATE,
            n_init=20,
            max_iter=300
        )

        labels = model.fit_predict(X)

        inertia = model.inertia_

        silhouette = silhouette_score(
            X,
            labels,
            sample_size=min(SILHOUETTE_SAMPLE_SIZE, len(X)),
            random_state=RANDOM_STATE
        )

        results.append({
            "k": k,
            "inertia": inertia,
            "silhouette_score": silhouette
        })

        logger.info(
            "K = %s | Inertia = %.2f | Silhouette = %.4f",
            k,
            inertia,
            silhouette
        )

    # -----------------------------------------------------
    # SAVE RESULTS
    # -----------------------------------------------------

    results_df = pd.DataFrame(results)

    results_df.to_csv(RESULTS_FILE, index=False)

    print("\n" + "=" * 70)
    print("K-MEANS CLUSTER EVALUATION RESULTS")
    print("=" * 70)

    print(results_df.round(4).to_string(index=False))

    best_silhouette = results_df.loc[
        results_df["silhouette_score"].idxmax()
    ]

    print("\nHighest sampled silhouette score:")
    print("K:", int(best_silhouette["k"]))
    print("Score:", round(best_silhouette["silhouette_score"], 4))

    # -----------------------------------------------------
    # ELBOW METHOD PLOT
    # -----------------------------------------------------

    plt.figure(figsize=(9, 6))

    plt.plot(
        results_df["k"],
        results_df["inertia"],
        marker="o"
    )

    plt.title("Elbow Method for Optimal K")
    plt.xlabel("Number of Clusters (K)")
    plt.ylabel("Inertia")
    plt.xticks(list(K_VALUES))
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(ELBOW_PLOT, dpi=300)
    plt.show()

    # -----------------------------------------------------
    # SILHOUETTE SCORE PLOT
    # -----------------------------------------------------

    plt.figure(figsize=(9, 6))

    plt.plot(
        results_df["k"],
        results_df["silhouette_score"],
        marker="o"
    )

    plt.title("Silhouette Score by Number of Clusters")
    plt.xlabel("Number of Clusters (K)")
    plt.ylabel("Silhouette Score")
    plt.xticks(list(K_VALUES))
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(SILHOUETTE_PLOT, dpi=300)
    plt.show()

    # -----------------------------------------------------
    # COMPLETION
    # -----------------------------------------------------

    logger.info("Evaluation completed")

    print("\nGenerated files:")
    print(RESULTS_FILE)
    print(ELBOW_PLOT)
    print(SILHOUETTE_PLOT)


if __name__ == "__main__":
    evaluate_clusters()
