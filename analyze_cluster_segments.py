
import pandas as pd
from pathlib import Path
from scipy.stats import chi2_contingency


BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = (
    BASE_DIR
    / "outputs"
    / "route_cluster_assignments.csv"
)

OUTPUT_DIR = BASE_DIR / "outputs"


def analyze_segments():

    df = pd.read_csv(INPUT_FILE)

    print("=" * 70)
    print("CLUSTER AND STATION RELATIONSHIP ANALYSIS")
    print("=" * 70)

    # -------------------------------------------------
    # 1. STATION DISTRIBUTION BY CLUSTER
    # -------------------------------------------------

    station_counts = pd.crosstab(
        df["station_code"],
        df["cluster"]
    )

    station_percentages = pd.crosstab(
        df["station_code"],
        df["cluster"],
        normalize="index"
    ).mul(100).round(2)

    print("\n1. ROUTE COUNTS BY STATION AND CLUSTER")
    print(station_counts.to_string())

    print("\n2. CLUSTER PERCENTAGE WITHIN EACH STATION")
    print(station_percentages.to_string())

    # -------------------------------------------------
    # 2. CHI-SQUARE TEST
    # -------------------------------------------------

    chi2, p_value, dof, expected = chi2_contingency(
        station_counts
    )

    n = station_counts.to_numpy().sum()
    rows, columns = station_counts.shape

    cramers_v = (
        (chi2 / (n * min(rows - 1, columns - 1))) ** 0.5
    )

    print("\n3. CHI-SQUARE TEST")
    print("Chi-square statistic:", round(chi2, 4))
    print("Degrees of freedom:", dof)
    print("P-value:", p_value)
    print("Cramer's V:", round(cramers_v, 4))

    if p_value < 0.05:
        print(
            "Interpretation: Cluster membership is "
            "statistically associated with station."
        )
    else:
        print(
            "Interpretation: No statistically significant "
            "association detected between station and cluster."
        )

    # -------------------------------------------------
    # 3. ROUTE SCORE BY CLUSTER
    # -------------------------------------------------

    score_percentages = pd.crosstab(
        df["cluster"],
        df["route_score"],
        normalize="index"
    ).mul(100).round(2)

    print("\n4. ROUTE SCORE DISTRIBUTION BY CLUSTER (%)")
    print(score_percentages.to_string())

    # -------------------------------------------------
    # 4. ROUTE COUNT BY STATION
    # -------------------------------------------------

    station_summary = (
        df.groupby("station_code")
        .agg(
            total_routes=("route_id", "count"),
            cluster_0=("cluster", lambda x: (x == 0).sum()),
            cluster_1=("cluster", lambda x: (x == 1).sum())
        )
    )

    station_summary["cluster_0_pct"] = (
        station_summary["cluster_0"]
        / station_summary["total_routes"] * 100
    ).round(2)

    station_summary["cluster_1_pct"] = (
        station_summary["cluster_1"]
        / station_summary["total_routes"] * 100
    ).round(2)

    station_summary.to_csv(
        OUTPUT_DIR / "station_cluster_analysis.csv"
    )

    station_percentages.to_csv(
        OUTPUT_DIR / "station_cluster_percentages.csv"
    )

    print("\n5. STATION SUMMARY")
    print(station_summary.to_string())

    print("\nGenerated files:")
    print(OUTPUT_DIR / "station_cluster_analysis.csv")
    print(OUTPUT_DIR / "station_cluster_percentages.csv")

    print("\nANALYSIS COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    analyze_segments()
