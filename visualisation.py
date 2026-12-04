"""Save diagnostic and cluster visualisations."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA


def save_elbow_plot(metrics, output_dir: Path):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(metrics["k"], metrics["inertia"], marker="o")
    ax.set(title="Elbow Method", xlabel="Number of clusters (K)", ylabel="Inertia")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "elbow_method.png", dpi=160)
    plt.close(fig)


def save_silhouette_plot(metrics, output_dir: Path):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(metrics["k"], metrics["silhouette_score"], marker="o")
    ax.set(title="Silhouette Score by K", xlabel="Number of clusters (K)", ylabel="Silhouette score")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "silhouette_scores.png", dpi=160)
    plt.close(fig)


def save_cluster_plot(X, labels, output_dir: Path):
    coords = PCA(n_components=2, random_state=42).fit_transform(X)
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.scatterplot(x=coords[:, 0], y=coords[:, 1], hue=labels.astype(str),
                    palette="tab10", s=35, alpha=0.75, ax=ax)
    ax.set(title="K-Means Route Clusters (PCA projection)",
           xlabel="Principal component 1", ylabel="Principal component 2")
    fig.tight_layout()
    fig.savefig(output_dir / "route_clusters_pca.png", dpi=160)
    plt.close(fig)
