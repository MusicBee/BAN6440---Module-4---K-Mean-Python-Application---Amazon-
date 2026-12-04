"""Data validation, feature selection and scaling."""
from typing import List, Tuple
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

ID_COLUMNS = ["route_id", "station_code", "route_score"]
FEATURE_COLUMNS = [
    "executor_capacity_cm3", "stop_count", "dropoff_count", "package_count",
    "packages_per_dropoff", "mean_service_seconds", "total_service_seconds",
    "latitude_span", "longitude_span", "unique_zone_count",
    "observed_sequence_count",
]


def prepare_features(frame: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, SimpleImputer, StandardScaler, List[str]]:
    """Return cleaned metadata, scaled feature matrix and fitted transformers."""
    if frame.empty:
        raise ValueError("Input route table is empty.")
    usable = [c for c in FEATURE_COLUMNS if c in frame.columns]
    if len(usable) < 2:
        raise ValueError("At least two numeric route features are required.")
    numeric = frame[usable].apply(pd.to_numeric, errors="coerce")
    numeric = numeric.replace([float("inf"), float("-inf")], pd.NA)
    valid = numeric.notna().any(axis=1)
    numeric = numeric.loc[valid].copy()
    metadata = frame.loc[valid].reset_index(drop=True).copy()
    if len(numeric) < 2:
        raise ValueError("At least two usable routes are required for clustering.")
    # Remove all-null and constant columns to avoid useless or unstable dimensions.
    usable = [c for c in numeric.columns if numeric[c].notna().any() and numeric[c].nunique(dropna=True) > 1]
    if len(usable) < 2:
        raise ValueError("Fewer than two varying numeric features remain after validation.")
    numeric = numeric[usable]
    imputer = SimpleImputer(strategy="median")
    imputed = imputer.fit_transform(numeric)
    scaler = StandardScaler()
    scaled = pd.DataFrame(scaler.fit_transform(imputed), columns=usable, index=metadata.index)
    return metadata, scaled, imputer, scaler, usable
