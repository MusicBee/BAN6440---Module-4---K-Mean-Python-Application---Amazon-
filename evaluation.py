"""Cluster evaluation and summary metrics."""
import pandas as pd
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score


def evaluate_clusters(X: pd.DataFrame, labels) -> pd.DataFrame:
    unique = set(labels)
    if len(unique) < 2 or len(unique) >= len(X):
        raise ValueError("Evaluation requires between 2 and n-1 distinct clusters.")
    return pd.DataFrame([{
        "observations": len(X),
        "number_of_clusters": len(unique),
        "silhouette_score": silhouette_score(X, labels),
        "davies_bouldin_score": davies_bouldin_score(X, labels),
        "calinski_harabasz_score": calinski_harabasz_score(X, labels),
    }])
