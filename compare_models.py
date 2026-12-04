
import pandas as pd
from pathlib import Path
from sklearn.metrics import adjusted_rand_score

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"

baseline_file = OUTPUT_DIR / "route_cluster_assignments.csv"
adjusted_file = OUTPUT_DIR / "station_adjusted_assignments.csv"

baseline = pd.read_csv(baseline_file)
adjusted = pd.read_csv(adjusted_file)

comparison = baseline[
    ["route_id", "cluster"]
].merge(
    adjusted[["route_id", "station_adjusted_cluster"]],
    on="route_id",
    how="inner",
    validate="one_to_one"
)

if len(comparison) != len(baseline):
    raise ValueError("Some routes were not matched")

ari = adjusted_rand_score(
    comparison["cluster"],
    comparison["station_adjusted_cluster"]
)

cross_tab = pd.crosstab(
    comparison["cluster"],
    comparison["station_adjusted_cluster"]
)

print("=" * 70)
print("BASELINE VS STATION-ADJUSTED MODEL COMPARISON")
print("=" * 70)

print("\nMatched routes:", len(comparison))

print("\nADJUSTED RAND INDEX")
print(round(ari, 4))

print("\nCLUSTER CROSS-TABULATION")
print(cross_tab.to_string())

print("\nINTERPRETATION")

if ari >= 0.75:
    print("Strong agreement between the two clustering solutions.")
elif ari >= 0.50:
    print("Moderate agreement between the two clustering solutions.")
elif ari >= 0.25:
    print("Limited agreement between the two clustering solutions.")
else:
    print("Low agreement between the two clustering solutions.")

print("\nCOMPARISON COMPLETED")
print("=" * 70)
