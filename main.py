"""End-to-end Amazon last-mile route clustering application."""
import argparse
from pathlib import Path
import joblib
import pandas as pd

from config import RAW_DATA_DIR, OUTPUT_DIR, MODEL_DIR, MAX_ROUTES, RANDOM_STATE, K_MIN, K_MAX, N_INIT
from data_loader import load_route_records, routes_to_frame
from preprocessing import prepare_features
from clustering import evaluate_k_values, fit_kmeans, profile_clusters
from evaluation import evaluate_clusters
from visualisation import save_elbow_plot, save_silhouette_plot, save_cluster_plot


def run(data_dir: Path = RAW_DATA_DIR, max_routes=MAX_ROUTES, chosen_k=None):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Reading route files from: {data_dir}")
    records = load_route_records(data_dir, max_routes=max_routes)
    routes = routes_to_frame(records)
    routes.to_csv(OUTPUT_DIR / "route_features_raw.csv", index=False)
    print(f"Extracted {len(routes):,} route records.")

    metadata, X, imputer, scaler, features = prepare_features(routes)
    metrics = evaluate_k_values(X, K_MIN, K_MAX, RANDOM_STATE, N_INIT)
    metrics.to_csv(OUTPUT_DIR / "cluster_selection_metrics.csv", index=False)

    if chosen_k is None:
        # Use the best silhouette score as a reproducible default; inspect the
        # elbow plot and business interpretability before final submission.
        chosen_k = int(metrics.loc[metrics["silhouette_score"].idxmax(), "k"])
    model, labels = fit_kmeans(X, chosen_k, RANDOM_STATE, N_INIT)

    result = metadata.copy()
    result["cluster"] = labels.values
    result.to_csv(OUTPUT_DIR / "route_clusters.csv", index=False)
    profile_clusters(result, labels, features).to_csv(OUTPUT_DIR / "cluster_profiles.csv")
    evaluate_clusters(X, labels).to_csv(OUTPUT_DIR / "final_evaluation.csv", index=False)

    save_elbow_plot(metrics, OUTPUT_DIR)
    save_silhouette_plot(metrics, OUTPUT_DIR)
    save_cluster_plot(X, labels, OUTPUT_DIR)

    joblib.dump({
        "model": model, "imputer": imputer, "scaler": scaler,
        "feature_columns": features, "selected_k": chosen_k,
    }, MODEL_DIR / "kmeans_route_model.joblib")

    print("\nCluster selection metrics:")
    print(metrics.to_string(index=False))
    print("\nFinal evaluation:")
    print(pd.read_csv(OUTPUT_DIR / "final_evaluation.csv").to_string(index=False))
    print(f"\nSelected K={chosen_k}. Outputs saved in {OUTPUT_DIR}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cluster Amazon last-mile delivery routes.")
    parser.add_argument("--data-dir", type=Path, default=RAW_DATA_DIR)
    parser.add_argument("--max-routes", type=int, default=MAX_ROUTES,
                        help="Use 0 to process all routes in downloaded data.")
    parser.add_argument("--k", type=int, default=None, help="Optional manually selected K.")
    args = parser.parse_args()
    run(args.data_dir, None if args.max_routes == 0 else args.max_routes, args.k)
