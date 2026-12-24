"""
Member 4 — Density-Based & Distribution-Based Clustering Models
Owner: عبدالله محمد علي سيد (Team Leader) | Branch: feat/dbscan-gmm

Implements two additional clustering families studied in Lectures 5 & 8:
1. DBSCAN (Density-Based Spatial Clustering of Applications with Noise) + k-distance plot
2. Gaussian Mixture Models (GMM) + BIC/AIC component selection
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.cluster import DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors

from src.models_kmeans_hierarchical import _plot_pca_clusters, evaluate_labels

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PLOTS_DIR = PROJECT_ROOT / "outputs" / "plots"


def run_dbscan(
    X_scaled: np.ndarray,
    X_pca: np.ndarray,
    plots_dir: Path = PLOTS_DIR,
) -> dict:
    """Plot k-distance graph and fit DBSCAN with optimal (eps, min_samples)."""
    plots_dir.mkdir(parents=True, exist_ok=True)

    # 1. k-distance plot (k = 5) to guide eps selection
    nn = NearestNeighbors(n_neighbors=5).fit(X_scaled)
    distances, _ = nn.kneighbors(X_scaled)
    k_dists = np.sort(distances[:, -1])

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(k_dists, linewidth=2, color="#805ad5")
    ax.set_title("DBSCAN 5-Nearest-Neighbor Distance Plot (Knee Guide for eps)")
    ax.set_xlabel("Points Sorted by Distance")
    ax.set_ylabel("5th Nearest Neighbor Distance (eps)")
    plt.tight_layout()
    fig.savefig(plots_dir / "08_dbscan_kdistance.png", dpi=150)
    plt.close(fig)

    # 2. Search over eps & min_samples (require >=2 clusters and <30% noise)
    best_score = -1.0
    best_model = None
    best_labels = None
    best_params = {}

    for eps in np.arange(0.5, 2.55, 0.1):
        for min_samples in [3, 4, 5, 6, 8, 10]:
            model = DBSCAN(eps=round(float(eps), 2), min_samples=min_samples)
            labels = model.fit_predict(X_scaled)
            metrics = evaluate_labels(X_scaled, labels)
            noise_ratio = metrics["noise_points"] / len(X_scaled)
            if (
                metrics["n_clusters"] >= 2
                and noise_ratio <= 0.30
                and not np.isnan(metrics["silhouette"])
                and metrics["silhouette"] > best_score
            ):
                best_score = metrics["silhouette"]
                best_model = model
                best_labels = labels
                best_params = {"eps": round(float(eps), 2), "min_samples": min_samples}

    if best_model is None:
        best_params = {"eps": 1.2, "min_samples": 5}
        best_model = DBSCAN(**best_params)
        best_labels = best_model.fit_predict(X_scaled)

    metrics = evaluate_labels(X_scaled, best_labels)
    _plot_pca_clusters(
        X_pca,
        best_labels,
        f"DBSCAN (eps={best_params['eps']}, min_samples={best_params['min_samples']})",
        plots_dir / "09_dbscan_clusters.png",
        metrics,
    )

    print(
        f"[DBSCAN] Best params={best_params} | Clusters={metrics['n_clusters']} | "
        f"Noise={metrics['noise_points']} | Silhouette={metrics['silhouette']:.4f} | "
        f"Davies-Bouldin={metrics['davies_bouldin']:.4f}"
    )
    return {
        "name": "DBSCAN",
        "model": best_model,
        "labels": best_labels,
        "best_params": best_params,
        "metrics": metrics,
    }


def run_gmm(
    X_scaled: np.ndarray,
    X_pca: np.ndarray,
    plots_dir: Path = PLOTS_DIR,
    k_range: range = range(2, 9),
) -> dict:
    """Fit Gaussian Mixture Models across n_components & covariance types."""
    plots_dir.mkdir(parents=True, exist_ok=True)

    # 1. BIC & AIC curve for full covariance
    bics, aics = [], []
    for k in k_range:
        gmm = GaussianMixture(n_components=k, covariance_type="full", random_state=42, n_init=5)
        gmm.fit(X_scaled)
        bics.append(gmm.bic(X_scaled))
        aics.append(gmm.aic(X_scaled))

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(list(k_range), bics, marker="o", label="BIC (lower is better)", color="#2b6cb0")
    ax.plot(list(k_range), aics, marker="s", label="AIC (lower is better)", color="#dd6b20")
    ax.set_title("Gaussian Mixture Model — BIC & AIC vs. Number of Components")
    ax.set_xlabel("Number of Components (K)")
    ax.set_ylabel("Information Criterion")
    ax.legend()
    plt.tight_layout()
    fig.savefig(plots_dir / "10_gmm_bic_aic.png", dpi=150)
    plt.close(fig)

    # 2. Best GMM by Silhouette Score
    best_score = -1.0
    best_model = None
    best_labels = None
    best_params = {}

    for cov_type in ["full", "tied", "diag", "spherical"]:
        for k in k_range:
            model = GaussianMixture(
                n_components=k,
                covariance_type=cov_type,
                random_state=42,
                n_init=10,
            )
            labels = model.fit_predict(X_scaled)
            metrics = evaluate_labels(X_scaled, labels)
            if not np.isnan(metrics["silhouette"]) and metrics["silhouette"] > best_score:
                best_score = metrics["silhouette"]
                best_model = model
                best_labels = labels
                best_params = {"n_components": k, "covariance_type": cov_type}

    metrics = evaluate_labels(X_scaled, best_labels)
    _plot_pca_clusters(
        X_pca,
        best_labels,
        f"Gaussian Mixture Model (K={best_params['n_components']}, {best_params['covariance_type']})",
        plots_dir / "11_gmm_clusters.png",
        metrics,
    )

    print(
        f"[GMM] Best params={best_params} | Silhouette={metrics['silhouette']:.4f} | "
        f"Davies-Bouldin={metrics['davies_bouldin']:.4f}"
    )
    return {
        "name": "Gaussian Mixture (GMM)",
        "model": best_model,
        "labels": best_labels,
        "best_params": best_params,
        "metrics": metrics,
    }


if __name__ == "__main__":
    from src.preprocessing import preprocess_data

    data = preprocess_data(save_artifacts=False)
    run_dbscan(data["X_scaled"], data["X_pca"])
    run_gmm(data["X_scaled"], data["X_pca"])
