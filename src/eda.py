"""
Member 1 — Exploratory Data Analysis (EDA)
Owner: محمد محمود مبروك | Branch: feat/eda

Loads the raw Palmer Penguins LTER dataset, inspects data quality issues
(missing values, duplicates, constant columns, invalid entries), and saves
EDA visualizations to outputs/plots/.
"""

import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "penguins_lter.csv"
PLOTS_DIR = PROJECT_ROOT / "outputs" / "plots"

NUMERIC_COLS = [
    "Culmen Length (mm)",
    "Culmen Depth (mm)",
    "Flipper Length (mm)",
    "Body Mass (g)",
    "Delta 15 N (o/oo)",
    "Delta 13 C (o/oo)",
]


def load_raw_data(data_path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the raw penguins_lter.csv dataset."""
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found at {data_path}")
    return pd.read_csv(data_path)


def run_eda(data_path: Path = DATA_PATH, plots_dir: Path = PLOTS_DIR) -> dict:
    """Run full exploratory data analysis and save plots."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    df = load_raw_data(data_path)

    print("=" * 65)
    print("EXPLORATORY DATA ANALYSIS — PALMER PENGUINS (LTER RAW DATASET)")
    print("=" * 65)
    print(f"Dataset shape       : {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"Exact duplicate rows: {df.duplicated().sum()}")

    missing = df.isna().sum()
    missing_nonzero = missing[missing > 0].sort_values(ascending=False)
    print("\nColumns with missing values:")
    for col, cnt in missing_nonzero.items():
        pct = 100.0 * cnt / len(df)
        print(f"  - {col:<22s}: {cnt:3d} ({pct:5.1f}%)")

    constant_cols = [c for c in df.columns if df[c].nunique(dropna=True) <= 1]
    print(f"\nConstant columns (no variance): {constant_cols}")

    if "Sex" in df.columns:
        print(f"\nRaw 'Sex' value counts: {df['Sex'].value_counts(dropna=False).to_dict()}")
        invalid_sex = (df["Sex"] == ".").sum()
        if invalid_sex:
            print(f"  -> Found {invalid_sex} invalid '.' entry in 'Sex' (will be treated as NaN).")

    print("\nNumerical feature summary:")
    print(df[NUMERIC_COLS].describe().round(2).to_string())

    # 1. Missing values plot
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(9, 4.5))
    missing_nonzero.plot(kind="barh", ax=ax, color="#2b6cb0")
    ax.set_title("Missing Values per Column (Raw Palmer Penguins LTER)")
    ax.set_xlabel("Number of Missing Entries")
    ax.invert_yaxis()
    for idx, val in enumerate(missing_nonzero.values):
        ax.text(val + 2, idx, f"{val} ({100*val/len(df):.1f}%)", va="center", fontsize=9)
    plt.tight_layout()
    fig.savefig(plots_dir / "01_missing_values.png", dpi=150)
    plt.close(fig)

    # 2. Numerical feature distributions & boxplots
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, col in zip(axes.flat, NUMERIC_COLS):
        sns.histplot(df[col].dropna(), kde=True, ax=ax, color="#3182ce", bins=22)
        ax.set_title(col, fontsize=11)
        ax.set_xlabel("")
    fig.suptitle("Distributions of Numerical Features (Before Cleaning)", fontsize=14, y=1.01)
    plt.tight_layout()
    fig.savefig(plots_dir / "02_feature_distributions.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 3. Correlation heatmap
    fig, ax = plt.subplots(figsize=(8, 6))
    corr = df[NUMERIC_COLS].corr()
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        square=True,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Feature Correlation Matrix")
    plt.tight_layout()
    fig.savefig(plots_dir / "03_correlation_heatmap.png", dpi=150)
    plt.close(fig)

    print(f"\nSaved EDA plots to {plots_dir}")
    return {
        "n_rows": int(df.shape[0]),
        "n_cols": int(df.shape[1]),
        "duplicates": int(df.duplicated().sum()),
        "missing_counts": missing_nonzero.to_dict(),
        "constant_cols": constant_cols,
    }


if __name__ == "__main__":
    run_eda()
