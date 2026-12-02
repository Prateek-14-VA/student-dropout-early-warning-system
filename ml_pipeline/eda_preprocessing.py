import json
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend safe for Windows/servers
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, BASE_DIR)

from ml_pipeline.feature_mappings import (
    ADMISSION_FEATURES,
    SEMESTER_1_RAW_FEATURES,
    SEMESTER_STAGE_FEATURES,
    FUTURE_LEAKAGE_COLUMNS,
    TARGET_COLUMN,
    CATEGORY_LABELS,
)

RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
EDA_IMG_DIR = os.path.join(BASE_DIR, "app", "static", "img", "eda")

os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs(EDA_IMG_DIR, exist_ok=True)

sns.set_theme(style="whitegrid", palette="muted", font_scale=1.05)


def engineer_semester_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create domain-specific first-semester features without any 2nd-semester leakage:
    - sem1_pass_ratio: ratio of approved units to enrolled units
    - sem1_failed_units: enrolled units minus approved units
    - sem1_eval_ratio: ratio of evaluations attempted to enrolled units
    - grade_drop: difference between normalized admission grade (0-20 scale) and 1st sem grade (0-20 scale)
    """
    data = df.copy()

    enrolled = data["Curricular units 1st sem (enrolled)"].astype(float)
    approved = data["Curricular units 1st sem (approved)"].astype(float)
    evals = data["Curricular units 1st sem (evaluations)"].astype(float)
    sem1_grade = data["Curricular units 1st sem (grade)"].astype(float)
    adm_grade = data["Admission grade"].astype(float)

    data["sem1_pass_ratio"] = np.where(enrolled > 0, approved / enrolled, 0.0)
    data["sem1_failed_units"] = np.maximum(0.0, enrolled - approved)
    data["sem1_eval_ratio"] = np.where(enrolled > 0, evals / enrolled, 0.0)

    # Admission grade in UCI #697 is on a 0-200 scale; 1st sem grade is on a 0-20 scale.
    normalized_adm_grade = adm_grade / 10.0
    data["grade_drop"] = normalized_adm_grade - sem1_grade

    return data


def generate_eda_charts(df: pd.DataFrame) -> dict:
    """Generate and save 4 exploratory data analysis plots and compute summary metrics."""
    summary = {
        "total_records": int(len(df)),
        "duplicate_rows": int(df.duplicated().sum()),
        "missing_values": int(df.isnull().sum().sum()),
        "class_distribution": {},
        "dropout_rate_by_tuition_paid": {},
        "dropout_rate_by_scholarship": {},
        "dropout_rate_by_debtor": {},
        "dropout_rate_by_gender": {},
    }

    # 1. Target Class Distribution
    counts = df[TARGET_COLUMN].value_counts().reindex(["Dropout", "Enrolled", "Graduate"])
    for cls, cnt in counts.items():
        summary["class_distribution"][cls] = {
            "count": int(cnt),
            "percentage": round(float(cnt / len(df) * 100), 2),
        }

    fig, ax = plt.subplots(figsize=(7, 4.5))
    colors = ["#dc3545", "#ffc107", "#198754"]
    bars = ax.bar(counts.index, counts.values, color=colors, edgecolor="black", linewidth=0.7)
    ax.set_title("UCI #697 Target Class Distribution (n = 4,424)", fontweight="bold", pad=12)
    ax.set_ylabel("Number of Students")
    ax.set_ylim(0, max(counts.values) * 1.15)
    for bar, cnt in zip(bars, counts.values):
        pct = cnt / len(df) * 100
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 45,
            f"{cnt:,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    plt.tight_layout()
    plt.savefig(os.path.join(EDA_IMG_DIR, "01_target_distribution.png"), dpi=160)
    plt.close(fig)

    # 2. Financial Factors vs Dropout Rate
    df_viz = df.copy()
    df_viz["is_dropout"] = (df_viz[TARGET_COLUMN] == "Dropout").astype(int)
    df_viz["Tuition_Status"] = df_viz["Tuition fees up to date"].map({1: "Fees Paid", 0: "Fees Unpaid"})
    df_viz["Scholarship_Status"] = df_viz["Scholarship holder"].map({1: "Scholarship", 0: "No Scholarship"})
    df_viz["Debtor_Status"] = df_viz["Debtor"].map({1: "Debtor", 0: "Non-Debtor"})
    df_viz["Gender_Label"] = df_viz["Gender"].map({1: "Male", 0: "Female"})

    for k, v in (df_viz.groupby("Tuition_Status")["is_dropout"].mean() * 100).items():
        summary["dropout_rate_by_tuition_paid"][k] = round(float(v), 2)
    for k, v in (df_viz.groupby("Scholarship_Status")["is_dropout"].mean() * 100).items():
        summary["dropout_rate_by_scholarship"][k] = round(float(v), 2)
    for k, v in (df_viz.groupby("Debtor_Status")["is_dropout"].mean() * 100).items():
        summary["dropout_rate_by_debtor"][k] = round(float(v), 2)
    for k, v in (df_viz.groupby("Gender_Label")["is_dropout"].mean() * 100).items():
        summary["dropout_rate_by_gender"][k] = round(float(v), 2)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3), sharey=True)
    fin_specs = [
        ("Tuition_Status", "Tuition Fees Status", ["#198754", "#dc3545"]),
        ("Scholarship_Status", "Scholarship Status", ["#6c757d", "#0d6efd"]),
        ("Debtor_Status", "Debtor Status", ["#198754", "#fd7e14"]),
    ]
    for ax, (col, title, pal) in zip(axes, fin_specs):
        rates = df_viz.groupby(col)["is_dropout"].mean() * 100
        bars = ax.bar(rates.index, rates.values, color=pal, edgecolor="black", linewidth=0.7)
        ax.set_title(title, fontweight="bold")
        ax.set_ylim(0, 100)
        for bar, val in zip(bars, rates.values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 2,
                f"{val:.1f}%",
                ha="center",
                fontweight="bold",
            )
    axes[0].set_ylabel("Dropout Rate (%)")
    plt.suptitle("Impact of Financial & Socio-Economic Factors on Dropout Rate", fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(EDA_IMG_DIR, "02_financial_dropout_rates.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 3. Age at Admission & Admission Grade Distributions by Outcome
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    order = ["Dropout", "Enrolled", "Graduate"]
    palette = {"Dropout": "#dc3545", "Enrolled": "#ffc107", "Graduate": "#198754"}

    sns.boxplot(data=df_viz, x=TARGET_COLUMN, y="Age at enrollment", order=order, hue=TARGET_COLUMN, palette=palette, legend=False, ax=axes[0])
    axes[0].set_title("Age at Admission vs Outcome", fontweight="bold")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Age at Enrollment (Years)")

    sns.boxplot(data=df_viz, x=TARGET_COLUMN, y="Admission grade", order=order, hue=TARGET_COLUMN, palette=palette, legend=False, ax=axes[1])
    axes[1].set_title("Admission Grade vs Outcome", fontweight="bold")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Admission Grade (0 - 200 Scale)")

    plt.tight_layout()
    plt.savefig(os.path.join(EDA_IMG_DIR, "03_age_and_admission_grade.png"), dpi=160)
    plt.close(fig)

    # 4. First-Semester Pass Ratio & Grade vs Outcome
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.boxplot(data=df_viz, x=TARGET_COLUMN, y="sem1_pass_ratio", order=order, hue=TARGET_COLUMN, palette=palette, legend=False, ax=axes[0])
    axes[0].set_title("1st Semester Pass Ratio vs Outcome", fontweight="bold")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Pass Ratio (Approved / Enrolled)")

    sns.boxplot(data=df_viz, x=TARGET_COLUMN, y="Curricular units 1st sem (grade)", order=order, hue=TARGET_COLUMN, palette=palette, legend=False, ax=axes[1])
    axes[1].set_title("1st Semester Grade Average vs Outcome", fontweight="bold")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("1st Semester Grade (0 - 20 Scale)")

    plt.tight_layout()
    plt.savefig(os.path.join(EDA_IMG_DIR, "04_sem1_performance_impact.png"), dpi=160)
    plt.close(fig)

    return summary


def main():
    print("=" * 75)
    print("PHASE 3: Data Cleaning, Feature Engineering & Exploratory Data Analysis")
    print("=" * 75)

    raw_697_path = os.path.join(RAW_DIR, "uci_697_dropout.csv")
    if not os.path.exists(raw_697_path):
        raise FileNotFoundError(f"Missing {raw_697_path}. Please run download_datasets.py first.")

    df_raw = pd.read_csv(raw_697_path)
    print(f"Loaded UCI #697: {df_raw.shape[0]} rows x {df_raw.shape[1]} columns")

    # Data Cleaning Checks
    dups = df_raw.duplicated().sum()
    if dups > 0:
        df_raw = df_raw.drop_duplicates().reset_index(drop=True)
        print(f"Removed {dups} duplicate rows.")
    else:
        print("Duplicate check: 0 duplicate rows found.")

    missing = df_raw.isnull().sum().sum()
    print(f"Missing value check: {missing} missing values found.")

    # Verify target classes
    valid_targets = {"Dropout", "Enrolled", "Graduate"}
    actual_targets = set(df_raw[TARGET_COLUMN].unique())
    assert actual_targets == valid_targets, f"Unexpected target labels: {actual_targets}"
    print(f"Target classes verified: {sorted(list(actual_targets))}")

    # Engineer Semester 1 features
    df_engineered = engineer_semester_features(df_raw)

    # Verify zero 2nd-semester leakage columns exist in Stage 1 or Stage 2 feature lists
    for leak_col in FUTURE_LEAKAGE_COLUMNS:
        assert leak_col not in ADMISSION_FEATURES, f"Leakage in Stage 1: {leak_col}"
        assert leak_col not in SEMESTER_STAGE_FEATURES, f"Leakage in Stage 2: {leak_col}"
    print("Data leakage audit PASSED: Zero 2nd-semester features included.")

    # Save Stage 1 (Admission) clean dataset
    df_stage1 = df_engineered[ADMISSION_FEATURES + [TARGET_COLUMN]].copy()
    stage1_path = os.path.join(PROCESSED_DIR, "admission_stage_clean.csv")
    df_stage1.to_csv(stage1_path, index=False)
    print(f"[SAVED] Stage 1 Dataset -> {stage1_path} ({df_stage1.shape[0]} rows x {df_stage1.shape[1]} cols)")

    # Save Stage 2 (Semester 1) clean dataset
    df_stage2 = df_engineered[SEMESTER_STAGE_FEATURES + [TARGET_COLUMN]].copy()
    stage2_path = os.path.join(PROCESSED_DIR, "semester_stage_clean.csv")
    df_stage2.to_csv(stage2_path, index=False)
    print(f"[SAVED] Stage 2 Dataset -> {stage2_path} ({df_stage2.shape[0]} rows x {df_stage2.shape[1]} cols)")

    # Generate EDA charts & statistical summary
    eda_summary = generate_eda_charts(df_engineered)
    summary_path = os.path.join(PROCESSED_DIR, "eda_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(eda_summary, f, indent=2)
    print(f"[SAVED] EDA Summary JSON -> {summary_path}")
    print(f"[SAVED] 4 EDA Visualizations -> {EDA_IMG_DIR}")

    print("\n--- Key Statistical Findings (UCI #697) ---")
    print(f"Dropout rate when Tuition Fees Unpaid : {eda_summary['dropout_rate_by_tuition_paid'].get('Fees Unpaid')}%")
    print(f"Dropout rate when Tuition Fees Paid   : {eda_summary['dropout_rate_by_tuition_paid'].get('Fees Paid')}%")
    print(f"Dropout rate without Scholarship      : {eda_summary['dropout_rate_by_scholarship'].get('No Scholarship')}%")
    print(f"Dropout rate with Scholarship         : {eda_summary['dropout_rate_by_scholarship'].get('Scholarship')}%")
    print(f"Dropout rate for Debtors              : {eda_summary['dropout_rate_by_debtor'].get('Debtor')}%")
    print(f"Dropout rate for Non-Debtors          : {eda_summary['dropout_rate_by_debtor'].get('Non-Debtor')}%")
    print("\nPhase 3 Preprocessing & EDA Completed Successfully!")


if __name__ == "__main__":
    main()
