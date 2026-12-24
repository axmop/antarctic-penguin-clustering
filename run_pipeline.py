"""
Master Pipeline Runner — Clustering Antarctic Penguin Species
Executes all 6 team modules end-to-end and generates all plots, tables, and saved models.
"""

from src.bonus_models import run_bonus_models
from src.eda import run_eda
from src.models_dbscan_gmm import run_dbscan, run_gmm
from src.models_kmeans_hierarchical import run_hierarchical, run_kmeans
from src.preprocessing import preprocess_data
from src.tuning_evaluation import compare_and_select_best, run_gridsearch_tuning


def main():
    # Step 1: Member 1 — EDA
    run_eda()

    # Step 2: Member 2 — Data Cleaning & Preprocessing
    data = preprocess_data(save_artifacts=True)
    X_scaled = data["X_scaled"]
    X_pca = data["X_pca"]

    # Step 3: Member 3 — K-Means & Agglomerative Hierarchical
    res_kmeans = run_kmeans(X_scaled, X_pca)
    res_hier = run_hierarchical(X_scaled, X_pca)

    # Step 4: Member 4 — DBSCAN & Gaussian Mixture Models
    res_dbscan = run_dbscan(X_scaled, X_pca)
    res_gmm = run_gmm(X_scaled, X_pca)

    # Step 5: Member 5 — GridSearchCV Tuning across all core models
    tuned_results = run_gridsearch_tuning(X_scaled)

    # Step 6: Member 6 — Bonus Newer Model (OPTICS — upgraded DBSCAN)
    bonus_results = run_bonus_models(X_scaled, X_pca)

    # Final comparison, justification & model export
    all_results = [
        {**res_kmeans, "category": "Core (Baseline)"},
        {**res_hier, "category": "Core (Baseline)"},
        {**res_dbscan, "category": "Core (Baseline)"},
        {**res_gmm, "category": "Core (Baseline)"},
        *tuned_results,
        *bonus_results,
    ]
    compare_and_select_best(
        all_results=all_results,
        X_scaled=X_scaled,
        X_pca=X_pca,
        df_clean=data["df_clean"],
        species_reference=data["species_reference"],
    )
    print("\nPipeline completed successfully! Launch GUI with: streamlit run app.py")


if __name__ == "__main__":
    main()
