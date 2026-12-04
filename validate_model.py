import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.metrics import adjusted_rand_score

BASE_DIR = Path(__file__).resolve().parent

FEATURE_FILE = BASE_DIR / "data/processed/route_features.csv"
SCALER_FILE = BASE_DIR / "models/standard_scaler.pkl"
MODEL_FILE = BASE_DIR / "models/kmeans_model.pkl"
ASSIGNMENT_FILE = BASE_DIR / "outputs/route_cluster_assignments.csv"

FEATURES = [
    "stop_count",
    "package_count",
    "packages_per_stop",
    "total_service_time_seconds",
    "avg_package_volume_cm3",
    "capacity_utilization"
]

print("=" * 70)
print("FINAL MODEL VALIDATION")
print("=" * 70)

# 1. Load files
features_df = pd.read_csv(FEATURE_FILE)
assignments_df = pd.read_csv(ASSIGNMENT_FILE)

scaler = joblib.load(SCALER_FILE)
model = joblib.load(MODEL_FILE)

print("\nLoaded feature records:", len(features_df))
print("Loaded assignment records:", len(assignments_df))

# 2. Validate data integrity
assert features_df["route_id"].is_unique, "Duplicate route IDs found"
assert assignments_df["route_id"].is_unique, "Duplicate assignment IDs found"
assert not features_df[FEATURES].isnull().any().any(), "Missing feature values"

# 3. Reproduce preprocessing
X = features_df[FEATURES].copy()
X["packages_per_stop"] = np.log1p(X["packages_per_stop"])

X_scaled = scaler.transform(X)

# 4. Generate fresh predictions
predictions = model.predict(X_scaled)

# 5. Compare predictions with saved assignments
comparison = assignments_df[["route_id", "cluster"]].merge(
    features_df[["route_id"]].assign(predicted_cluster=predictions),
    on="route_id",
    how="inner",
    validate="one_to_one"
)

ari = adjusted_rand_score(
    comparison["cluster"],
    comparison["predicted_cluster"]
)

exact_match_pct = (
    comparison["cluster"] == comparison["predicted_cluster"]
).mean() * 100

print("\nMatched records:", len(comparison))
print("Adjusted Rand Index:", round(ari, 4))
print("Exact assignment match:", round(exact_match_pct, 2), "%")

print("\nREPRODUCED CLUSTER DISTRIBUTION")
print(comparison["predicted_cluster"].value_counts().sort_index())

# 6. Final validation status
if len(comparison) == len(features_df) and ari == 1.0:
    print("\nVALIDATION PASSED")
    print("Saved model reproduces the original cluster assignments.")
else:
    print("\nVALIDATION FAILED")
    print("Investigate differences between saved and reproduced assignments.")

print("=" * 70)