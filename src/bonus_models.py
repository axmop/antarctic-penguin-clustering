"""
Member 6 — Bonus Newer Model Version (+3 Bonus Points)
Owner: مالك احمد محمد جمعة | Branch: feat/bonus-and-gui

Implements an upgraded/newer version of a basic clustering model studied in class:
- OPTICS (Ordering Points To Identify the Clustering Structure) — a density-ordering
  upgrade to DBSCAN (mentioned in Lecture 5) that handles varying cluster densities
  without requiring a single fixed `eps` radius.
"""

from pathlib import Path
from typing import List

import numpy as np
from sklearn.cluster import OPTICS

from src.models_kmeans_hierarchical import _plot_pca_clusters, evaluate_labels

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PLOTS_DIR = PROJECT_ROOT / "outputs" / "plots"


def run_bonus_models(
    X_scaled: np.ndarray,
    X_pca: np.ndarray,
    plots_dir: Path = PLOTS_DIR,
) -> List[dict]:
    """Train and evaluate OPTICS (upgraded version of DBSCAN) for bonus points."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    print("\n" + "=" * 65)
    print("BONUS NEWER MODEL VERSION — OPTICS (UPGRADED DBSCAN)")
    print("=" * 65)

    results = []

    best_opt, best_opt_score, best_opt_labels, best_opt_params = None, -1.0, None, {}
    for min_samples in [5, 8, 12, 15]:
        for xi in [0.03, 0.05, 0.08]:
            model = OPTICS(min_samples=min_samples, xi=xi, min_cluster_size=0.08)
            labels = model.fit_predict(X_scaled)
            m = evaluate_labels(X_scaled, labels)
            if (
                m["n_clusters"] >= 2
                and (m["noise_points"] / len(X_scaled)) <= 0.35
                and not np.isnan(m["silhouette"])
                and m["silhouette"] > best_opt_score
            ):
                best_opt_score = m["silhouette"]
                best_opt = model
                best_opt_labels = labels
                best_opt_params = {"min_samples": min_samples, "xi": xi}

    if best_opt is not None:
        m = evaluate_labels(X_scaled, best_opt_labels)
        print(
            f"[Bonus: OPTICS] Params={best_opt_params} | Clusters={m['n_clusters']} | "
            f"Noise={m['noise_points']} | Sil={m['silhouette']:.4f} | DB={m['davies_bouldin']:.4f}"
        )
        results.append({
            "name": "OPTICS (Bonus)",
            "category": "Bonus (Newer)",
            "model": best_opt,
            "labels": best_opt_labels,
            "best_params": best_opt_params,
            "metrics": m,
        })
        _plot_pca_clusters(
            X_pca,
            best_opt_labels,
            "Bonus Newer Model — OPTICS (Upgraded DBSCAN)",
            plots_dir / "14_bonus_best_clusters.png",
            m,
        )

    return results


if __name__ == "__main__":
    from src.preprocessing import preprocess_data

    data = preprocess_data(save_artifacts=False)
    run_bonus_models(data["X_scaled"], data["X_pca"])
