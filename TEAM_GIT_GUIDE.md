# Team GitHub Collaboration Guide (6 Members)

Follow this simple workflow so **every team member** has real commits, their own feature branch, and a merged Pull Request on GitHub.

---

## Step 0: Team Leader Creates the Repository
**Owner:** عبدالله محمد علي سيد (`931260074`)

1. Create a new GitHub repository (e.g., `antarctic-penguin-clustering`).
2. Go to **Settings → Collaborators → Add people** and invite all 5 teammates using their GitHub usernames/emails.
3. Push the initial skeleton (`README.md`, `requirements.txt`, `.gitignore`, `data/penguins_lter.csv`, `src/__init__.py`) to `main`:
   ```bash
   git init
   git branch -M main
   git add README.md requirements.txt .gitignore data/penguins_lter.csv src/__init__.py
   git commit -m "Initial project setup and Palmer Penguins LTER dataset"
   git remote add origin https://github.com/<LEADER_USERNAME>/antarctic-penguin-clustering.git
   git push -u origin main
   ```

---

## Step 1: Each Teammate Pushes Their Assigned Module on a Feature Branch

Each member clones the repo using **their own GitHub account**, creates their branch, adds their assigned file(s), pushes, and opens a **Pull Request** into `main` on GitHub.

| Member | Branch Name | Files to Add & Commit |
|---|---|---|
| **1. محمد محمود مبروك** | `feat/eda` | `src/eda.py` |
| **2. محمد محمود سيد هريدى** | `feat/preprocessing` | `src/preprocessing.py` |
| **3. محمد محمود ابراهيم** | `feat/kmeans-hierarchical` | `src/models_kmeans_hierarchical.py` |
| **4. عبدالله محمد علي سيد *(Team Leader)*** | `feat/dbscan-gmm` | `src/models_dbscan_gmm.py` |
| **5. محمد علي عزازي علي** | `feat/tuning-evaluation` | `src/tuning_evaluation.py` |
| **6. مالك احمد محمد جمعة** | `feat/bonus-and-gui` | `src/bonus_models.py`, `app.py`, `run_pipeline.py`, `notebooks/penguin_clustering_analysis.ipynb` |

### Commands for Each Teammate (Copy & Paste)
```bash
# 1. Clone the repository (first time only)
git clone https://github.com/<LEADER_USERNAME>/antarctic-penguin-clustering.git
cd antarctic-penguin-clustering

# 2. Pull the latest main branch and create your feature branch
git checkout main
git pull origin main
git checkout -b <YOUR_BRANCH_NAME>

# 3. Copy/place your assigned file(s) in the repo, then stage & commit
git add <YOUR_FILES>
git commit -m "Add <brief description of your module>"

# 4. Push your branch to GitHub
git push -u origin <YOUR_BRANCH_NAME>
```

5. Open the repository on GitHub → click **Compare & pull request** → write a short summary of your module → click **Create pull request**.
6. Have another teammate review and click **Merge pull request**!

---

## Tips for the Individual Discussion (6 Points)
Make sure each teammate can explain their own file:
- **Member 1 (EDA):** Why `Comments` (92% missing), `Region`/`Stage` (constant), and `'.'` in `Sex` needed attention.
- **Member 2 (Preprocessing):** Why `Species` was dropped (unsupervised learning), how missing values & `'.'` were fixed, and why `StandardScaler` is required before distance-based clustering.
- **Member 3 (K-Means & Hierarchical):** How the Elbow Method, Silhouette Score, and Ward Dendrogram work, and why $K=6$ emerged (3 species × 2 sexes).
- **Member 4 (DBSCAN & GMM):** How `eps` & `min_samples` work (k-distance plot), why DBSCAN labels boundary points as noise (`-1`), and how GMM uses probabilistic soft clustering + BIC/AIC.
- **Member 5 (`GridSearchCV` & Metrics):** How `GridSearchCV` works with a custom Silhouette scorer, what Silhouette Score (higher = better) and Davies-Bouldin Index (lower = better) measure, and why K-Means was chosen for deployment while OPTICS/DBSCAN topped Silhouette.
- **Member 6 (Bonus Newer Model):** How OPTICS improves on DBSCAN by ordering points by reachability distance to handle varying cluster densities without a single fixed `eps` (achieving the project's #1 Silhouette Score of `0.4910`).
