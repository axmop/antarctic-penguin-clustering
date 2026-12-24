# 🐧 Clustering Antarctic Penguin Species

**Helwan National University — Faculty of Computers and Information Technology**  
**Machine Learning Course Project (Academic Year 2026/2027 — Fall Semester)**

---

## Team Members

| # | Name | Student ID | Role / Branch |
|---|---|---|---|
| 1 | محمد محمود مبروك | `931240317` | `feat/eda` — Exploratory Data Analysis |
| 2 | محمد محمود سيد هريدى | `931240316` | `feat/preprocessing` — Data Cleaning & Preprocessing Pipeline |
| 3 | محمد محمود ابراهيم | `931240315` | `feat/kmeans-hierarchical` — K-Means & Agglomerative Hierarchical |
| 4 | عبدالله محمد علي سيد *(Team Leader)* | `931260074` | `feat/dbscan-gmm` — DBSCAN & Gaussian Mixture Models (GMM) |
| 5 | محمد علي عزازي علي | `931240313` | `feat/tuning-evaluation` — `GridSearchCV` Tuning & Evaluation |
| 6 | مالك احمد محمد جمعة | `931240288` | `feat/bonus-and-gui` — Bonus Newer Model (OPTICS — Upgraded DBSCAN) |

---

## Project Overview

This project applies **unsupervised clustering** to the raw **Palmer Archipelago (Antarctica) LTER Penguin Dataset** (`data/penguins_lter.csv`, 344 rows × 17 columns) to uncover natural biological groupings of penguins **without using species labels during training**.

### Data Cleaning & Preprocessing Highlights
- **Target Leakage Prevention:** Removed `Species` before training (retained strictly for post-hoc cluster interpretation).
- **Metadata & High-Missingness Removal:** Dropped `Comments` (92.4% missing), constant columns (`Region`, `Stage`), and ID/date columns (`studyName`, `Sample Number`, `Individual ID`, `Date Egg`).
- **Corrupted Category Fix:** Replaced the invalid `'.'` entry in `Sex` with `NaN`.
- **Missing Values & Duplicates:** Checked duplicates, dropped 2 completely empty measurement rows, and imputed 32 remaining missing entries (median for numeric, mode for categorical).
- **Outliers, Encoding & Scaling:** Applied IQR outlier checking/clipping, One-Hot Encoding (`Sex_MALE`), and `StandardScaler` so large-magnitude features (`Body Mass (g)`) do not dominate distance calculations.

---

## Model Comparison Results

All studied clustering families were trained, tuned with `GridSearchCV` (using a custom Silhouette scorer), and compared alongside our **Bonus newer model version (OPTICS — upgraded DBSCAN)**:

| Model | Category | Clusters | Noise | Silhouette (↑) | Davies-Bouldin (↓) | Calinski-Harabasz (↑) | Post-Hoc Species ARI |
|---|---|---:|---:|---:|---:|---:|---:|
| **OPTICS (Bonus)** | Bonus (Newer) | 6 | 86 | **0.4910** | **0.7859** | **262.71** | **0.5744** |
| **DBSCAN (GridSearchCV)** | Core (Tuned) | 6 | 76 | 0.4848 | 0.8052 | 260.97 | 0.5527 |
| **K-Means (GridSearchCV)** | Core (Tuned) | 6 | 0 | 0.4165 | 0.9255 | 249.27 | 0.4803 |
| **GMM (GridSearchCV)** | Core (Tuned) | 6 | 0 | 0.4162 | 0.9250 | 249.19 | 0.4772 |
| **Agglomerative (GridSearchCV)** | Core (Tuned) | 6 | 0 | 0.4135 | 0.9223 | 245.61 | 0.4979 |

### Why Did All Models Find 6 Clusters? (Key Biological Insight)
Antarctic penguins exhibit strong **sexual dimorphism** (males are consistently heavier with larger bills/flippers than females of the same species). Because `Sex_MALE` is included alongside physical and isotope features, the models naturally discovered **6 distinct biological subgroups** — **3 Species × 2 Sexes** (Male/Female Adelie, Male/Female Gentoo, Male/Female Chinstrap).

### Model Selection Justification
- **Highest Unsupervised Metric Score:** **OPTICS (Bonus)** achieved the highest Silhouette Score (**0.4910**) and lowest Davies-Bouldin Index (**0.7859**), followed closely by **DBSCAN (0.4848)**, because density-based methods isolate ambiguous boundary points as noise.
- **Best Full-Coverage Deployable Model:** **K-Means (`K=6`, `k-means++`)** achieved the best Silhouette (**0.4165**) among models that assign **100% of penguins** (0 noise points) and support direct `.predict()` inference on unseen measurements—making it the ideal model to power our interactive **Streamlit GUI**.

---

## Project Structure

```text
penguin-clustering/
├── data/
│   └── penguins_lter.csv                 # Raw Palmer Penguins LTER dataset
├── notebooks/
│   └── penguin_clustering_analysis.ipynb # Full executed notebook with inline plots
├── src/
│   ├── eda.py                            # Member 1: EDA & raw data visualizations
│   ├── preprocessing.py                  # Member 2: Cleaning, encoding, scaling, PCA
│   ├── models_kmeans_hierarchical.py     # Member 3: K-Means & Agglomerative + Dendrogram
│   ├── models_dbscan_gmm.py              # Member 4: DBSCAN & GMM + k-dist/BIC plots
│   ├── tuning_evaluation.py              # Member 5: GridSearchCV, metrics, comparison
│   └── bonus_models.py                   # Member 6: Bonus Newer Model (OPTICS — upgraded DBSCAN)
├── outputs/
│   ├── plots/                            # 14 generated EDA & clustering figures
│   ├── models/                           # Saved preprocessor.joblib & best_model.joblib
│   ├── model_comparison.csv              # Full benchmark comparison table
│   └── cluster_profiles.csv              # Per-cluster biological averages
├── app.py                                # Member 6: Interactive Streamlit GUI (+2 Bonus)
├── run_pipeline.py                       # Master script to run all steps end-to-end
├── requirements.txt
└── TEAM_GIT_GUIDE.md                     # Step-by-step Git branch/PR guide for all 6 members
```

---

## How to Run

```bash
# 1. Create & activate virtual environment
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the full ML pipeline (generates all plots, tables & saved models)
python run_pipeline.py

# 4. Launch the interactive Streamlit GUI
streamlit run app.py
```
