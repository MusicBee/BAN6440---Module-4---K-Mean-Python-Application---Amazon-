
import pandas as pd
from pathlib import Path
from itertools import combinations

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "route_features.csv"
)

df = pd.read_csv(INPUT_FILE)

# Candidate operational features for clustering
candidate_features = [
    "stop_count",
    "package_count",
    "packages_per_stop",
    "total_service_time_seconds",
    "avg_service_time_seconds",
    "total_package_volume_cm3",
    "avg_package_volume_cm3",
    "executor_capacity_cm3",
    "capacity_utilization"
]

X = df[candidate_features].copy()

print("=" * 70)
print("ROUTE FEATURE ANALYSIS")
print("=" * 70)

# 1. Dataset integrity
print("\n1. DATASET INTEGRITY")
print("Rows:", len(df))
print("Unique route IDs:", df["route_id"].nunique())
print("Duplicate route IDs:", df["route_id"].duplicated().sum())
print("Missing candidate feature values:")
print(X.isnull().sum())

# 2. Constant and near-constant features
print("\n2. FEATURE VARIABILITY")

for column in candidate_features:
    print(
        f"{column}: "
        f"unique={X[column].nunique()}, "
        f"std={X[column].std():.4f}"
    )

# 3. Correlation analysis
print("\n3. CORRELATION MATRIX")
correlation = X.corr()

print(correlation.round(2).to_string())

print("\nHIGHLY CORRELATED FEATURE PAIRS (|r| >= 0.85)")

high_correlations = []

for col1, col2 in combinations(candidate_features, 2):
    value = correlation.loc[col1, col2]

    if abs(value) >= 0.85:
        high_correlations.append((col1, col2, value))

if high_correlations:
    for col1, col2, value in high_correlations:
        print(f"{col1} vs {col2}: {value:.3f}")
else:
    print("No highly correlated pairs found.")

# 4. Skewness analysis
print("\n4. FEATURE SKEWNESS")

skewness = X.skew().sort_values(
    key=lambda values: values.abs(),
    ascending=False
)

print(skewness.round(3).to_string())

# 5. Outlier analysis using IQR
print("\n5. OUTLIER ANALYSIS (IQR METHOD)")

for column in candidate_features:
    q1 = X[column].quantile(0.25)
    q3 = X[column].quantile(0.75)

    iqr = q3 - q1

    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    outliers = X[
        (X[column] < lower_bound) |
        (X[column] > upper_bound)
    ]

    print(
        f"{column}: "
        f"{len(outliers)} outliers "
        f"({len(outliers) / len(X) * 100:.2f}%)"
    )

# 6. Final summary
print("\n6. FEATURE ANALYSIS COMPLETED")
print("=" * 70)
