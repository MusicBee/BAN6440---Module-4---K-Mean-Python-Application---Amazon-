"""K-Means model selection and final clustering."""
from typing import Dict, Tuple
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def evaluate_k_values(X: pd.DataFrame, k_min: int = 2, k_max: int = 10,
                      random_state: int = 42, n_init: int = 20) -> pd.DataFrame:
    """Calculate inertia and silhouette score for candidate cluster counts."""
    n = len(X)
    upper = min(k_max, n - 1)
    lower = max(2, k_min)
    if upper < lower:
        raise ValueError("Not enough observations to evaluate the requested K range.")
    results = []
    for k in range(lower, upper + 1):
        model = KMeans(n_clusters=k, random_state=random_state, n_init=n_init)
        labels = model.fit_predict(X)
        score = silhouette_score(X, labels) if len(set(labels)) > 1 else float("nan")
        results.append({"k": k, "inertia": model.inertia_, "silhouette_score": score})
    return pd.DataFrame(results)


def fit_kmeans(X: pd.DataFrame, k: int, random_state: int = 42,
               n_init: int = 20) -> Tuple[KMeans, pd.Series]:
    if k < 2 or k >= len(X):
        raise ValueError("k must be at least 2 and smaller than the number of rows.")
    model = KMeans(n_clusters=k, random_state=random_state, n_init=n_init)
    labels = pd.Series(model.fit_predict(X), index=X.index, name="cluster")
    return model, labels


def profile_clusters(frame: pd.DataFrame, labels: pd.Series, features) -> pd.DataFrame:
    work = frame.loc[labels.index].copy()
    work["cluster"] = labels
    return work.groupby("cluster")[features].mean(numeric_only=True).round(2)
