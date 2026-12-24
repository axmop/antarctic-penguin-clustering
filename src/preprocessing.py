"""
Member 2 — Data Cleaning & Preprocessing Pipeline
Owner: محمد محمود سيد هريدى | Branch: feat/preprocessing

Cleans the raw Palmer Penguins LTER dataset for unsupervised clustering:
1. Strips target label ('Species') so clustering is strictly unsupervised.
2. Drops high-missingness ('Comments') and non-feature metadata/constant columns.
3. Fixes corrupted categorical values ('.' in 'Sex' -> NaN).
4. Removes duplicate rows.
5. Imputes missing values (median for numeric, mode for categorical).
6. Detects and handles outliers via IQR clipping (Winsorization).
7. Encodes categorical features (One-Hot Encoding) and scales numerical features
   using StandardScaler.
8. Saves the fitted preprocessing bundle for reuse in models and the Streamlit GUI.
"""

from pathlib import Path
from typing import Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "penguins_lter.csv"
MODELS_DIR = PROJECT_ROOT / "outputs" / "models"

DROP_METADATA_COLS = [
    "studyName",
    "Sample Number",
    "Region",
    "Stage",
    "Individual ID",
    "Date Egg",
    "Comments",
]

PHYSICAL_NUMERIC_COLS = [
    "Culmen Length (mm)",
    "Culmen Depth (mm)",
    "Flipper Length (mm)",
    "Body Mass (g)",
]

ISOTOPE_NUMERIC_COLS = [
    "Delta 15 N (o/oo)",
    "Delta 13 C (o/oo)",
]

ALL_NUMERIC_COLS = PHYSICAL_NUMERIC_COLS + ISOTOPE_NUMERIC_COLS
CATEGORICAL_COLS = ["Sex"]


def _clip_outliers_iqr(df: pd.DataFrame, cols: list[str], factor: float = 1.5) -> Tuple[pd.DataFrame, dict]:
    """Detect and cap extreme outliers per numeric column using the IQR rule."""
    df_out = df.copy()
    outlier_report = {}
    for col in cols:
        q1 = df_out[col].quantile(0.25)
        q3 = df_out[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - factor * iqr
        upper = q3 + factor * iqr
        mask = (df_out[col] < lower) | (df_out[col] > upper)
        outlier_report[col] = int(mask.sum())
        df_out[col] = df_out[col].clip(lower=lower, upper=upper)
    return df_out, outlier_report


def preprocess_data(
    data_path: Path = DATA_PATH,
    save_artifacts: bool = True,
    models_dir: Path = MODELS_DIR,
) -> dict:
    """
    Execute the complete unsupervised preprocessing pipeline.

    Returns a dictionary containing:
      - X_scaled (np.ndarray): Scaled feature matrix ready for clustering.
      - X_pca (np.ndarray): 2D PCA projection for cluster visualization.
      - feature_names (list[str]): Names of the final encoded features.
      - df_clean (pd.DataFrame): Cleaned unscaled DataFrame (features only).
      - species_reference (pd.Series): Original species labels (post-hoc interpretation ONLY).
      - scaler (StandardScaler): Fitted scaler.
      - pca (PCA): Fitted 2D PCA transformer.
      - report (dict): Summary statistics of cleaning operations.
    """
    raw_df = pd.read_csv(data_path)
    initial_rows = len(raw_df)

    # 1. Remove exact duplicates
    dedup_df = raw_df.drop_duplicates().reset_index(drop=True)
    duplicates_removed = initial_rows - len(dedup_df)

    # 2. Separate ground-truth Species (STRICTLY excluded from training)
    species_series = (
        dedup_df["Species"].str.split().str[0]
        if "Species" in dedup_df.columns
        else pd.Series(["Unknown"] * len(dedup_df))
    )

    # 3. Drop metadata, constant columns, high-missingness 'Comments', and target 'Species'
    cols_to_drop = [c for c in DROP_METADATA_COLS + ["Species", "Island", "Clutch Completion"] if c in dedup_df.columns]
    df = dedup_df.drop(columns=cols_to_drop).copy()

    # 4. Fix corrupted '.' value in Sex
    invalid_sex_count = int((df["Sex"] == ".").sum()) if "Sex" in df.columns else 0
    if "Sex" in df.columns:
        df["Sex"] = df["Sex"].replace(".", np.nan)

    # 5. Drop rows where ALL 4 core physical measurements are missing (empty records)
    core_missing_mask = df[PHYSICAL_NUMERIC_COLS].isna().all(axis=1)
    empty_rows_dropped = int(core_missing_mask.sum())
    df = df.loc[~core_missing_mask].reset_index(drop=True)
    species_series = species_series.loc[~core_missing_mask].reset_index(drop=True)

    # 6. Impute remaining missing values
    num_imputer = SimpleImputer(strategy="median")
    cat_imputer = SimpleImputer(strategy="most_frequent")

    missing_before_impute = int(df.isna().sum().sum())
    df[ALL_NUMERIC_COLS] = num_imputer.fit_transform(df[ALL_NUMERIC_COLS])
    df[CATEGORICAL_COLS] = cat_imputer.fit_transform(df[CATEGORICAL_COLS])

    # 7. Outlier detection & IQR clipping on numeric features
    df, outlier_report = _clip_outliers_iqr(df, ALL_NUMERIC_COLS, factor=1.5)

    # 8. Encode categorical column ('Sex' -> Sex_MALE binary indicator)
    df_encoded = pd.get_dummies(df, columns=CATEGORICAL_COLS, drop_first=True, dtype=float)
    feature_names = list(df_encoded.columns)

    # 9. Feature scaling (StandardScaler)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_encoded.values)

    # 10. 2D PCA for visualization
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)

    report = {
        "initial_rows": initial_rows,
        "duplicates_removed": duplicates_removed,
        "invalid_sex_fixed": invalid_sex_count,
        "empty_rows_dropped": empty_rows_dropped,
        "missing_values_imputed": missing_before_impute,
        "outliers_clipped": outlier_report,
        "final_rows": len(df_encoded),
        "final_features": feature_names,
        "pca_explained_variance_ratio": pca.explained_variance_ratio_.round(4).tolist(),
    }

    print("=" * 65)
    print("DATA CLEANING & PREPROCESSING SUMMARY")
    print("=" * 65)
    print(f"Initial rows                : {report['initial_rows']}")
    print(f"Duplicate rows removed      : {report['duplicates_removed']}")
    print(f"Invalid '.' in Sex fixed    : {report['invalid_sex_fixed']}")
    print(f"All-null measurement rows   : {report['empty_rows_dropped']} dropped")
    print(f"Remaining missing imputed   : {report['missing_values_imputed']}")
    print(f"Outliers clipped (IQR 1.5x) : {report['outliers_clipped']}")
    print(f"Final clean shape           : {report['final_rows']} rows x {len(feature_names)} features")
    print(f"Final features              : {feature_names}")
    print(f"PCA 2D explained variance   : {sum(pca.explained_variance_ratio_)*100:.1f}%")

    if save_artifacts:
        models_dir.mkdir(parents=True, exist_ok=True)
        bundle = {
            "scaler": scaler,
            "pca": pca,
            "num_imputer": num_imputer,
            "cat_imputer": cat_imputer,
            "feature_names": feature_names,
            "numeric_cols": ALL_NUMERIC_COLS,
            "categorical_cols": CATEGORICAL_COLS,
            "feature_medians": df[ALL_NUMERIC_COLS].median().to_dict(),
            "feature_mins": df[ALL_NUMERIC_COLS].min().to_dict(),
            "feature_maxs": df[ALL_NUMERIC_COLS].max().to_dict(),
        }
        joblib.dump(bundle, models_dir / "preprocessor.joblib")
        df_encoded.to_csv(models_dir.parent / "cleaned_penguins.csv", index=False)
        print(f"Saved preprocessor bundle to {models_dir / 'preprocessor.joblib'}")

    return {
        "X_scaled": X_scaled,
        "X_pca": X_pca,
        "feature_names": feature_names,
        "df_clean": df,
        "df_encoded": df_encoded,
        "species_reference": species_series,
        "scaler": scaler,
        "pca": pca,
        "report": report,
    }


def transform_single_input(user_input: dict, bundle: dict) -> Tuple[np.ndarray, np.ndarray]:
    """Transform a single penguin measurement dict using the saved preprocessor bundle."""
    row = {col: float(user_input[col]) for col in bundle["numeric_cols"]}
    sex_val = str(user_input.get("Sex", "MALE")).strip().upper()
    row["Sex_MALE"] = 1.0 if sex_val == "MALE" else 0.0

    X_df = pd.DataFrame([row])[bundle["feature_names"]]
    X_scaled = bundle["scaler"].transform(X_df.values)
    X_pca = bundle["pca"].transform(X_scaled)
    return X_scaled, X_pca


if __name__ == "__main__":
    preprocess_data()
