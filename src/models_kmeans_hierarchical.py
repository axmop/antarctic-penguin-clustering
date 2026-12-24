"""
Member 3 — Centroid-Based & Hierarchical Clustering Models
Owner: محمد محمود ابراهيم | Branch: feat/kmeans-hierarchical

Implements two core clustering families studied in Lectures 5 & 8:
1. K-Means Clustering (with Elbow Method & Silhouette Score sweep for K=2..10)
2. Agglomerative Hierarchical Clustering (with Ward Dendrogram & linkage comparison)
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PLOTS_DIR = PROJECT_ROOT / "outputs" / "plots"


def evaluate_labels(X: np.ndarray, labels: np.ndarray) -> dict:
    """Compute Silhouette, Davies-Bouldin, and Calinski-Harabasz metrics."""
    unique_labels = set(labels)
    valid_clusters = [c for c in unique_labels if c != -1]
    noise_count = int(np.sum(labels == -1))

    if len(valid_clusters) < 2:
        return {
            "n_clusters": len(valid_clusters),
            "noise_points": noise_count,
            "silhouette": np.nan,
            "davies_bouldin": np.nan,
            "calinski_harabasz": np.nan,
        }

    mask = labels != -1
    X_eval, y_eval = X[mask], labels[mask]
    return {
        "n_clusters": len(valid_clusters),
        "noise_points": noise_count,
        "silhouette": float(silhouette_score(X_eval, y_eval)),
        "davies_bouldin": float(davies_bouldin_score(X_eval, y_eval)),
        "calinski_harabasz": float(calinski_harabasz_score(X_eval, y_eval)),
    }


def _plot_pca_clusters(
    X_pca: np.ndarray,
    labels: np.ndarray,
    title: str,
    save_path: Path,
    metrics: dict,
) -> None:
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(8, 5.5))
    unique_labels = sorted(set(labels))
    palette = sns.color_palette("Set2", max(len(unique_labels), 3))

    for idx, lbl in enumerate(unique_labels):
        mask = labels == lbl
        color = "#718096" if lbl == -1 else palette[idx % len(palette)]
        marker = "x" if lbl == -1 else "o"
        name = "Noise (-1)" if lbl == -1 else f"Cluster {lbl}"
        ax.scatter(
            X_pca[mask, 0],
            X_pca[mask, 1],
            c=[color],
            label=f"{name} (n={mask.sum()})",
            marker=marker,
            s=55,
            alpha=0.85,
            edgecolors="k" if lbl != -1 else "none",
            linewidths=0.4,
        )

    subtitle = (
        f"Silhouette={metrics['silhouette']:.3f} | "
        f"Davies-Bouldin={metrics['davies_bouldin']:.3f}"
        if not np.isnan(metrics["silhouette"])
        else "Insufficient clusters for scoring"
    )
    ax.set_title(f"{title}\n({subtitle})", fontsize=12)
    ax.set_xlabel("PCA Component 1")
    ax.set_ylabel("PCA Component 2")
    ax.legend(frameon=True, loc="best")
    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def run_kmeans(
    X_scaled: np.ndarray,
    X_pca: np.ndarray,
    plots_dir: Path = PLOTS_DIR,
    k_range: range = range(2, 11),
) -> dict:
    """Run K-Means across k_range, plot Elbow/Silhouette, and fit optimal K."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    inertias, silhouettes, dbs = [], [], []

    for k in k_range:
        km = KMeans(n_clusters=k, init="k-means++", n_init=20, random_state=42)
        labels = km.fit_predict(X_scaled)
        inertias.append(km.inertia_)
        silhouettes.append(silhouette_score(X_scaled, labels))
        dbs.append(davies_bouldin_score(X_scaled, labels))

    best_idx = int(np.argmax(silhouettes))
    best_k = list(k_range)[best_idx]

    # Plot Elbow + Silhouette curves
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    axes[0].plot(list(k_range), inertias, marker="o", linewidth=2, color="#2b6cb0")
    axes[0].set_title("K-Means Elbow Method (WCSS / Inertia)")
    axes[0].set_xlabel("Number of Clusters (K)")
    axes[0].set_ylabel("Inertia (WCSS)")

    axes[1].plot(list(k_range), silhouettes, marker="s", linewidth=2, color="#2f855a")
    axes[1].axvline(best_k, color="#e53e3e", linestyle="--", label=f"Best K={best_k}")
    axes[1].set_title("K-Means Silhouette Score vs. K")
    axes[1].set_xlabel("Number of Clusters (K)")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].legend()

    plt.tight_layout()
    fig.savefig(plots_dir / "04_kmeans_elbow_silhouette.png", dpi=150)
    plt.close(fig)

    best_model = KMeans(n_clusters=best_k, init="k-means++", n_init=20, random_state=42)
    best_labels = best_model.fit_predict(X_scaled)
    metrics = evaluate_labels(X_scaled, best_labels)

    _plot_pca_clusters(
        X_pca,
        best_labels,
        f"K-Means Clustering (K={best_k})",
        plots_dir / "05_kmeans_clusters.png",
        metrics,
    )

    print(
        f"[K-Means] Best K={best_k} | Silhouette={metrics['silhouette']:.4f} | "
        f"Davies-Bouldin={metrics['davies_bouldin']:.4f}"
    )
    return {
        "name": "K-Means",
        "model": best_model,
        "labels": best_labels,
        "best_params": {"n_clusters": best_k, "init": "k-means++"},
        "metrics": metrics,
    }


def run_hierarchical(
    X_scaled: np.ndarray,
    X_pca: np.ndarray,
    plots_dir: Path = PLOTS_DIR,
    k_range: range = range(2, 8),
) -> dict:
    """Plot Ward dendrogram and fit best Agglomerative Hierarchical Clustering."""
    plots_dir.mkdir(parents=True, exist_ok=True)

    # 1. Dendrogram (Ward linkage)
    Z = linkage(X_scaled, method="ward")
    fig, ax = plt.subplots(figsize=(12, 5))
    dendrogram(Z, truncate_mode="lastp", p=30, leaf_rotation=90.0, leaf_font_size=9.0, ax=ax)
    ax.set_title("Agglomerative Hierarchical Clustering — Dendrogram (Ward Linkage, Top 30 Merges)")
    ax.set_xlabel("Cluster Size / Sample Index")
    ax.set_ylabel("Euclidean Distance")
    plt.tight_layout()
    fig.savefig(plots_dir / "06_hierarchical_dendrogram.png", dpi=150)
    plt.close(fig)

    # 2. Sweep k and linkage types
    best_score = -1.0
    best_model = None
    best_labels = None
    best_params = {}

    for link in ["ward", "complete", "average"]:
        for k in k_range:
            model = AgglomerativeClustering(n_clusters=k, linkage=link)
            labels = model.fit_predict(X_scaled)
            sil = silhouette_score(X_scaled, labels)
            if sil > best_score:
                best_score = sil
                best_model = model
                best_labels = labels
                best_params = {"n_clusters": k, "linkage": link}

    metrics = evaluate_labels(X_scaled, best_labels)
    _plot_pca_clusters(
        X_pca,
        best_labels,
        f"Agglomerative Hierarchical (K={best_params['n_clusters']}, {best_params['linkage']})",
        plots_dir / "07_hierarchical_clusters.png",
        metrics,
    )

    print(
        f"[Agglomerative] Best params={best_params} | Silhouette={metrics['silhouette']:.4f} | "
        f"Davies-Bouldin={metrics['davies_bouldin']:.4f}"
    )
    return {
        "name": "Agglomerative Hierarchical",
        "model": best_model,
        "labels": best_labels,
        "best_params": best_params,
        "metrics": metrics,
    }


if __name__ == "__main__":
    from src.preprocessing import preprocess_data

    data = preprocess_data(save_artifacts=False)
    run_kmeans(data["X_scaled"], data["X_pca"])
    run_hierarchical(data["X_scaled"], data["X_pca"])
