"""
Member 5 — GridSearchCV Hyperparameter Tuning & Model Evaluation
Owner: محمد علي عزازي علي | Branch: feat/tuning-evaluation

Uses scikit-learn's GridSearchCV with a custom Silhouette scorer to tune
hyperparameters across all studied clustering models, compares every model
on Silhouette Score, Davies-Bouldin Index, and Calinski-Harabasz Index,
selects and justifies the best model, and saves cluster profiles + the
trained winning model for deployment in the Streamlit GUI.
"""

from pathlib import Path
from typing import List

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import GridSearchCV

from src.models_kmeans_hierarchical import evaluate_labels

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
PLOTS_DIR = OUTPUTS_DIR / "plots"
MODELS_DIR = OUTPUTS_DIR / "models"


def clustering_silhouette_scorer(estimator, X) -> float:
    """Custom GridSearchCV scorer for unsupervised clustering models."""
    if hasattr(estimator, "predict"):
        labels = estimator.predict(X)
    elif hasattr(estimator, "labels_"):
        labels = estimator.labels_
    else:
        labels = estimator.fit_predict(X)

    unique = set(labels)
    valid = [c for c in unique if c != -1]
    noise_ratio = float(np.sum(labels == -1)) / len(X)
    if len(valid) < 2 or noise_ratio > 0.30:
        return -1.0

    mask = labels != -1
    return float(silhouette_score(X[mask], labels[mask]))


def run_gridsearch_tuning(X_scaled: np.ndarray) -> List[dict]:
    """Run GridSearchCV on all 4 studied clustering algorithms."""
    n = len(X_scaled)
    # Single full-dataset split for unsupervised clustering GridSearchCV
    unsupervised_cv = [(np.arange(n), np.arange(n))]

    search_specs = [
        (
            "K-Means (GridSearchCV)",
            KMeans(random_state=42),
            {
                "n_clusters": [2, 3, 4, 5, 6],
                "init": ["k-means++", "random"],
                "n_init": [10, 20],
            },
        ),
        (
            "Agglomerative (GridSearchCV)",
            AgglomerativeClustering(),
            {
                "n_clusters": [2, 3, 4, 5, 6],
                "linkage": ["ward", "complete", "average"],
            },
        ),
        (
            "DBSCAN (GridSearchCV)",
            DBSCAN(),
            {
                "eps": [0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0],
                "min_samples": [3, 5, 7, 10],
            },
        ),
        (
            "GMM (GridSearchCV)",
            GaussianMixture(random_state=42, n_init=5),
            {
                "n_components": [2, 3, 4, 5, 6],
                "covariance_type": ["full", "tied", "diag", "spherical"],
            },
        ),
    ]

    print("=" * 65)
    print("HYPERPARAMETER TUNING WITH GridSearchCV")
    print("=" * 65)

    tuned_results = []
    for name, estimator, param_grid in search_specs:
        gs = GridSearchCV(
            estimator=estimator,
            param_grid=param_grid,
            scoring=clustering_silhouette_scorer,
            cv=unsupervised_cv,
            refit=True,
        )
        gs.fit(X_scaled)
        best_est = gs.best_estimator_
        if hasattr(best_est, "predict"):
            labels = best_est.predict(X_scaled)
        else:
            labels = best_est.labels_

        metrics = evaluate_labels(X_scaled, labels)
        print(
            f"[{name}] Best Params={gs.best_params_} | "
            f"Silhouette={metrics['silhouette']:.4f} | "
            f"Davies-Bouldin={metrics['davies_bouldin']:.4f}"
        )
        tuned_results.append(
            {
                "name": name,
                "category": "Core (Tuned)",
                "model": best_est,
                "labels": labels,
                "best_params": gs.best_params_,
                "metrics": metrics,
            }
        )

    return tuned_results


def compare_and_select_best(
    all_results: List[dict],
    X_scaled: np.ndarray,
    X_pca: np.ndarray,
    df_clean: pd.DataFrame,
    species_reference: pd.Series,
    outputs_dir: Path = OUTPUTS_DIR,
    plots_dir: Path = PLOTS_DIR,
    models_dir: Path = MODELS_DIR,
) -> dict:
    """
    Build the full comparison table, save comparison charts, profile the
    winning model's clusters, and persist the best deployable model.
    """
    outputs_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for res in all_results:
        m = res["metrics"]
        labels = res["labels"]
        mask = labels != -1
        ari = (
            float(adjusted_rand_score(species_reference[mask], labels[mask]))
            if mask.sum() > 0 and m["n_clusters"] >= 2
            else np.nan
        )
        rows.append(
            {
                "Model": res["name"],
                "Category": res.get("category", "Core"),
                "Clusters": m["n_clusters"],
                "Noise": m["noise_points"],
                "Silhouette (↑)": round(m["silhouette"], 4) if not np.isnan(m["silhouette"]) else np.nan,
                "Davies-Bouldin (↓)": round(m["davies_bouldin"], 4) if not np.isnan(m["davies_bouldin"]) else np.nan,
                "Calinski-Harabasz (↑)": round(m["calinski_harabasz"], 2) if not np.isnan(m["calinski_harabasz"]) else np.nan,
                "Post-Hoc Species ARI": round(ari, 4) if not np.isnan(ari) else np.nan,
                "Best Params": str(res["best_params"]),
            }
        )

    comp_df = pd.DataFrame(rows).sort_values(by="Silhouette (↑)", ascending=False).reset_index(drop=True)
    comp_df.to_csv(outputs_dir / "model_comparison.csv", index=False)

    print("\n" + "=" * 65)
    print("FINAL MODEL COMPARISON TABLE")
    print("=" * 65)
    print(comp_df.drop(columns=["Best Params"]).to_string(index=False))

    # Plot comparison bar charts (Silhouette & Davies-Bouldin)
    plot_df = comp_df.dropna(subset=["Silhouette (↑)", "Davies-Bouldin (↓)"])
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

    sns.barplot(data=plot_df, y="Model", x="Silhouette (↑)", hue="Category", ax=axes[0], dodge=False)
    axes[0].set_title("Silhouette Score by Model (Higher is Better)")
    axes[0].set_xlim(0, min(1.0, plot_df["Silhouette (↑)"].max() + 0.12))

    sns.barplot(data=plot_df, y="Model", x="Davies-Bouldin (↓)", hue="Category", ax=axes[1], dodge=False)
    axes[1].set_title("Davies-Bouldin Index by Model (Lower is Better)")

    plt.tight_layout()
    fig.savefig(plots_dir / "12_model_comparison.png", dpi=150)
    plt.close(fig)

    # Pick winning model: prefer best Silhouette among models that support .predict()
    # (for direct GUI inference) and have >= 3 biologically meaningful clusters when competitive,
    # while also reporting the overall #1 Silhouette model.
    overall_best_name = comp_df.iloc[0]["Model"]
    overall_best = next(r for r in all_results if r["name"] == overall_best_name)

    predictable = [
        r for r in all_results
        if hasattr(r["model"], "predict") and not np.isnan(r["metrics"]["silhouette"])
    ]
    predictable.sort(key=lambda r: r["metrics"]["silhouette"], reverse=True)
    deploy_best = predictable[0]

    # Build cluster profiles for the deployable winner
    profile_df = df_clean.copy()
    profile_df["Cluster"] = deploy_best["labels"]
    numeric_cols = profile_df.select_dtypes(include=[np.number]).columns.drop("Cluster")
    cluster_summary = profile_df.groupby("Cluster")[numeric_cols].mean().round(2)
    cluster_summary["Count"] = profile_df.groupby("Cluster").size()

    # Post-hoc species cross-tab (interpretation ONLY, never used in training)
    crosstab = pd.crosstab(
        pd.Series(deploy_best["labels"], name="Cluster"),
        pd.Series(species_reference.values, name="Actual Species (Post-Hoc Only)"),
    )
    cluster_summary["Dominant Species (Post-Hoc)"] = crosstab.idxmax(axis=1)
    cluster_summary.to_csv(outputs_dir / "cluster_profiles.csv")

    # Save cross-tab heatmap
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    sns.heatmap(crosstab, annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set_title(f"Post-Hoc Cluster vs. Species Alignment — {deploy_best['name']}")
    plt.tight_layout()
    fig.savefig(plots_dir / "13_cluster_species_alignment.png", dpi=150)
    plt.close(fig)

    # Build human-readable cluster descriptions for the Streamlit GUI
    cluster_descriptions = {}
    for cid, row in cluster_summary.iterrows():
        cluster_descriptions[int(cid)] = {
            "count": int(row["Count"]),
            "dominant_species": str(row["Dominant Species (Post-Hoc)"]),
            "mean_culmen_length": float(row["Culmen Length (mm)"]),
            "mean_culmen_depth": float(row["Culmen Depth (mm)"]),
            "mean_flipper_length": float(row["Flipper Length (mm)"]),
            "mean_body_mass": float(row["Body Mass (g)"]),
        }

    # Save deployable model bundle for app.py
    model_artifact = {
        "model_name": deploy_best["name"],
        "overall_top_model": overall_best["name"],
        "model": deploy_best["model"],
        "best_params": deploy_best["best_params"],
        "metrics": deploy_best["metrics"],
        "X_pca": X_pca,
        "labels": deploy_best["labels"],
        "cluster_descriptions": cluster_descriptions,
    }
    joblib.dump(model_artifact, models_dir / "best_model.joblib")

    print("\n" + "=" * 65)
    print(f"OVERALL #1 SILHOUETTE MODEL : {overall_best['name']} (Sil={overall_best['metrics']['silhouette']:.4f})")
    print(f"SAVED DEPLOYABLE GUI MODEL  : {deploy_best['name']} (Sil={deploy_best['metrics']['silhouette']:.4f})")
    print("=" * 65)
    print("\nCluster Profiles (Deployable Winner):")
    print(cluster_summary.to_string())

    return {
        "comparison_df": comp_df,
        "overall_best": overall_best,
        "deploy_best": deploy_best,
        "cluster_summary": cluster_summary,
    }
