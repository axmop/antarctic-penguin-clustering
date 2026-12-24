"""
Member 6 — Simple Interactive App / GUI (+2 Bonus Points)
Owner: عبدالله محمد علي سيد (Team Leader) | Branch: feat/bonus-and-gui

Streamlit web application allowing a user to enter Antarctic penguin
measurements and immediately see which cluster the final trained model
assigns it to, along with a live 2D PCA cluster plot and model benchmarks.

Run with:
    streamlit run app.py
"""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from src.preprocessing import transform_single_input

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "outputs" / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

st.set_page_config(
    page_title="Antarctic Penguin Species Clustering",
    page_icon="🐧",
    layout="wide",
)


@st.cache_resource
def load_artifacts():
    preprocessor = joblib.load(MODELS_DIR / "preprocessor.joblib")
    model_artifact = joblib.load(MODELS_DIR / "best_model.joblib")
    comparison_df = pd.read_csv(OUTPUTS_DIR / "model_comparison.csv")
    return preprocessor, model_artifact, comparison_df


def main():
    st.title("🐧 Clustering Antarctic Penguin Species")
    st.markdown(
        "Enter physical measurements of an Antarctic penguin below to see which "
        "**unsupervised cluster** our winning model assigns it to."
    )

    if not (MODELS_DIR / "best_model.joblib").exists():
        st.error("Trained model not found. Please run `python run_pipeline.py` first.")
        st.stop()

    prep, artifact, comp_df = load_artifacts()
    model = artifact["model"]
    medians = prep["feature_medians"]
    mins = prep["feature_mins"]
    maxs = prep["feature_maxs"]

    tab_predict, tab_results = st.tabs(["🔍 Predict Cluster", "📊 Model Comparison & Profiles"])

    with tab_predict:
        col_in, col_out = st.columns([1, 1.4], gap="large")

        with col_in:
            st.subheader("Penguin Measurements")
            culmen_len = st.slider(
                "Culmen (Bill) Length (mm)",
                float(round(mins["Culmen Length (mm)"], 1)),
                float(round(maxs["Culmen Length (mm)"], 1)),
                float(round(medians["Culmen Length (mm)"], 1)),
                step=0.1,
            )
            culmen_dep = st.slider(
                "Culmen (Bill) Depth (mm)",
                float(round(mins["Culmen Depth (mm)"], 1)),
                float(round(maxs["Culmen Depth (mm)"], 1)),
                float(round(medians["Culmen Depth (mm)"], 1)),
                step=0.1,
            )
            flipper_len = st.slider(
                "Flipper Length (mm)",
                float(round(mins["Flipper Length (mm)"], 1)),
                float(round(maxs["Flipper Length (mm)"], 1)),
                float(round(medians["Flipper Length (mm)"], 1)),
                step=1.0,
            )
            body_mass = st.slider(
                "Body Mass (g)",
                float(round(mins["Body Mass (g)"], 0)),
                float(round(maxs["Body Mass (g)"], 0)),
                float(round(medians["Body Mass (g)"], 0)),
                step=25.0,
            )
            sex = st.radio("Sex", ["MALE", "FEMALE"], horizontal=True)

            with st.expander("Optional: Stable Isotope Readings (defaults = dataset median)"):
                delta_15n = st.slider(
                    "Delta 15 N (o/oo)",
                    float(round(mins["Delta 15 N (o/oo)"], 2)),
                    float(round(maxs["Delta 15 N (o/oo)"], 2)),
                    float(round(medians["Delta 15 N (o/oo)"], 2)),
                    step=0.05,
                )
                delta_13c = st.slider(
                    "Delta 13 C (o/oo)",
                    float(round(mins["Delta 13 C (o/oo)"], 2)),
                    float(round(maxs["Delta 13 C (o/oo)"], 2)),
                    float(round(medians["Delta 13 C (o/oo)"], 2)),
                    step=0.05,
                )

            user_input = {
                "Culmen Length (mm)": culmen_len,
                "Culmen Depth (mm)": culmen_dep,
                "Flipper Length (mm)": flipper_len,
                "Body Mass (g)": body_mass,
                "Delta 15 N (o/oo)": delta_15n,
                "Delta 13 C (o/oo)": delta_13c,
                "Sex": sex,
            }

            X_scaled_new, X_pca_new = transform_single_input(user_input, prep)
            pred_cluster = int(model.predict(X_scaled_new)[0])

        with col_out:
            desc = artifact["cluster_descriptions"].get(pred_cluster, {})
            st.subheader(f"Assigned to: Cluster {pred_cluster}")
            st.caption(
                f"Active Model: **{artifact['model_name']}** | "
                f"Silhouette = **{artifact['metrics']['silhouette']:.3f}** | "
                f"Davies-Bouldin = **{artifact['metrics']['davies_bouldin']:.3f}**"
            )

            m1, m2, m3 = st.columns(3)
            m1.metric("Cluster Size", f"{desc.get('count', '-')} penguins")
            m2.metric("Typical Flipper", f"{desc.get('mean_flipper_length', 0):.1f} mm")
            m3.metric("Typical Mass", f"{desc.get('mean_body_mass', 0):.0f} g")

            st.info(
                f"**Post-Hoc Biological Profile:** Cluster {pred_cluster} aligns primarily with "
                f"**{desc.get('dominant_species', 'Unknown')}** penguins "
                f"(avg bill: {desc.get('mean_culmen_length', 0):.1f} × {desc.get('mean_culmen_depth', 0):.1f} mm)."
            )

            # Live 2D PCA plot with user's penguin starred
            sns.set_theme(style="whitegrid")
            fig, ax = plt.subplots(figsize=(7.5, 4.8))
            X_pca = artifact["X_pca"]
            labels = artifact["labels"]
            unique_lbls = sorted(set(labels))
            palette = sns.color_palette("Set2", max(len(unique_lbls), 3))

            for idx, lbl in enumerate(unique_lbls):
                mask = labels == lbl
                ax.scatter(
                    X_pca[mask, 0],
                    X_pca[mask, 1],
                    c=[palette[idx % len(palette)]],
                    label=f"Cluster {lbl}",
                    alpha=0.7,
                    s=45,
                )

            ax.scatter(
                X_pca_new[0, 0],
                X_pca_new[0, 1],
                c="#e53e3e",
                marker="*",
                s=340,
                edgecolors="black",
                linewidths=1.0,
                label="Your Penguin",
                zorder=5,
            )
            ax.set_title("Your Penguin in 2D PCA Cluster Space")
            ax.set_xlabel("PCA Component 1")
            ax.set_ylabel("PCA Component 2")
            ax.legend(loc="best", frameon=True)
            st.pyplot(fig)
            plt.close(fig)

    with tab_results:
        st.subheader("All Models Comparison (Core + GridSearchCV + Bonus)")
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

        if (OUTPUTS_DIR / "cluster_profiles.csv").exists():
            st.subheader("Winning Model — Cluster Feature Averages")
            st.dataframe(pd.read_csv(OUTPUTS_DIR / "cluster_profiles.csv"), use_container_width=True)


if __name__ == "__main__":
    main()
