import json
import os
import sys
from datetime import datetime
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, recall_score
from sklearn.model_selection import train_test_split

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, BASE_DIR)

from ml_pipeline.feature_mappings import ADMISSION_FEATURES, SEMESTER_STAGE_FEATURES, TARGET_COLUMN

PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
SAVED_MODELS_DIR = os.path.join(BASE_DIR, "saved_models")
EVAL_IMG_DIR = os.path.join(BASE_DIR, "app", "static", "img", "evaluation")
os.makedirs(EVAL_IMG_DIR, exist_ok=True)

sns.set_theme(style="whitegrid", font_scale=1.0)


def compute_subgroup_fairness(
    df_test: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    dropout_idx: int,
    group_col: str,
    group_map: dict,
) -> dict:
    """
    Evaluate Dropout-class Recall (TPR), False Positive Rate (FPR), and Predicted Dropout Rate
    across subgroups to audit algorithmic fairness.
    """
    y_true_bin = (y_true == dropout_idx).astype(int)
    y_pred_bin = (y_pred == dropout_idx).astype(int)

    subgroup_metrics = {}
    for code, label in group_map.items():
        mask = (df_test[group_col].values == code)
        if mask.sum() == 0:
            continue

        yt = y_true_bin[mask]
        yp = y_pred_bin[mask]

        tp = int(((yt == 1) & (yp == 1)).sum())
        fn = int(((yt == 1) & (yp == 0)).sum())
        fp = int(((yt == 0) & (yp == 1)).sum())
        tn = int(((yt == 0) & (yp == 0)).sum())

        tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        selection_rate = float(yp.mean())
        actual_rate = float(yt.mean())

        subgroup_metrics[label] = {
            "sample_size": int(mask.sum()),
            "actual_dropout_rate": round(actual_rate, 4),
            "predicted_dropout_rate": round(selection_rate, 4),
            "dropout_recall_tpr": round(float(tpr), 4),
            "false_positive_rate": round(float(fpr), 4),
        }

    # Equal Opportunity Difference = max(TPR) - min(TPR) across subgroups
    tprs = [m["dropout_recall_tpr"] for m in subgroup_metrics.values()]
    fprs = [m["false_positive_rate"] for m in subgroup_metrics.values()]
    eo_diff = round(float(max(tprs) - min(tprs)), 4) if len(tprs) >= 2 else 0.0
    fpr_diff = round(float(max(fprs) - min(fprs)), 4) if len(fprs) >= 2 else 0.0

    return {
        "attribute": group_col,
        "subgroups": subgroup_metrics,
        "equal_opportunity_diff": eo_diff,
        "fpr_disparity": fpr_diff,
    }


def generate_evaluation_plots(adm_metrics: dict, sem_metrics: dict, fairness_data: dict):
    """Create comparison charts for model metrics, confusion matrices, and fairness."""
    # 1. Stage 1 vs Stage 2 Comparison Chart
    models = ["Logistic Regression", "Random Forest", "XGBoost"]
    s1_f1 = [adm_metrics["models"][m]["test_macro_f1"] for m in models]
    s2_f1 = [sem_metrics["models"][m]["test_macro_f1"] for m in models]
    s1_rec = [adm_metrics["models"][m]["test_dropout_recall"] for m in models]
    s2_rec = [sem_metrics["models"][m]["test_dropout_recall"] for m in models]

    x = np.arange(len(models))
    width = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    b1 = axes[0].bar(x - width / 2, s1_f1, width, label="Stage 1: Admission", color="#6c757d")
    b2 = axes[0].bar(x + width / 2, s2_f1, width, label="Stage 2: Semester 1", color="#0d6efd")
    axes[0].set_title("Macro-F1 Score: Admission vs Semester 1", fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(models)
    axes[0].set_ylim(0, 1.0)
    axes[0].legend()
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.3f}", ha="center", fontsize=8.5, fontweight="bold")

    b3 = axes[1].bar(x - width / 2, s1_rec, width, label="Stage 1: Admission", color="#fd7e14")
    b4 = axes[1].bar(x + width / 2, s2_rec, width, label="Stage 2: Semester 1", color="#198754")
    axes[1].set_title("Dropout-Class Recall: Admission vs Semester 1", fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(models)
    axes[1].set_ylim(0, 1.0)
    axes[1].legend()
    for bar in list(b3) + list(b4):
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.3f}", ha="center", fontsize=8.5, fontweight="bold")

    plt.tight_layout()
    plt.savefig(os.path.join(EVAL_IMG_DIR, "stage_comparison_metrics.png"), dpi=160)
    plt.close(fig)

    # 2. Confusion Matrices for Selected Best Models
    class_names = adm_metrics["class_names"]
    best_s1 = adm_metrics["selected_model"]
    best_s2 = sem_metrics["selected_model"]
    cm_s1 = np.array(adm_metrics["models"][best_s1]["confusion_matrix"])
    cm_s2 = np.array(sem_metrics["models"][best_s2]["confusion_matrix"])

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.heatmap(cm_s1, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names, ax=axes[0])
    axes[0].set_title(f"Stage 1 Confusion Matrix ({best_s1})", fontweight="bold")
    axes[0].set_xlabel("Predicted Class")
    axes[0].set_ylabel("Actual Class")

    sns.heatmap(cm_s2, annot=True, fmt="d", cmap="Greens", xticklabels=class_names, yticklabels=class_names, ax=axes[1])
    axes[1].set_title(f"Stage 2 Confusion Matrix ({best_s2})", fontweight="bold")
    axes[1].set_xlabel("Predicted Class")
    axes[1].set_ylabel("Actual Class")

    plt.tight_layout()
    plt.savefig(os.path.join(EVAL_IMG_DIR, "confusion_matrices.png"), dpi=160)
    plt.close(fig)

    # 3. Gender Fairness Plot (Stage 2 Model)
    gender_sub = fairness_data["semester_stage"]["Gender"]["subgroups"]
    groups = list(gender_sub.keys())
    recalls = [gender_sub[g]["dropout_recall_tpr"] for g in groups]
    fprs = [gender_sub[g]["false_positive_rate"] for g in groups]

    gx = np.arange(len(groups))
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    r1 = ax.bar(gx - 0.18, recalls, 0.35, label="Dropout Recall (TPR)", color="#0d6efd")
    r2 = ax.bar(gx + 0.18, fprs, 0.35, label="False Positive Rate (FPR)", color="#dc3545")
    ax.set_title("Fairness Audit by Gender (Semester-Stage Model)", fontweight="bold")
    ax.set_xticks(gx)
    ax.set_xticklabels(groups)
    ax.set_ylim(0, 1.0)
    ax.legend()
    for bar in list(r1) + list(r2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.3f}", ha="center", fontweight="bold")

    plt.tight_layout()
    plt.savefig(os.path.join(EVAL_IMG_DIR, "fairness_audit_gender.png"), dpi=160)
    plt.close(fig)


def main():
    print("=" * 75)
    print("PHASE 6A: Unified Model Evaluation & Algorithmic Fairness Audit")
    print("=" * 75)

    adm_bundle = joblib.load(os.path.join(SAVED_MODELS_DIR, "admission_model.joblib"))
    sem_bundle = joblib.load(os.path.join(SAVED_MODELS_DIR, "semester_model.joblib"))

    with open(os.path.join(SAVED_MODELS_DIR, "admission_metrics.json"), "r") as f:
        adm_metrics = json.load(f)
    with open(os.path.join(SAVED_MODELS_DIR, "semester_metrics.json"), "r") as f:
        sem_metrics = json.load(f)

    df_sem = pd.read_csv(os.path.join(PROCESSED_DIR, "semester_stage_clean.csv"))
    le = sem_bundle["label_encoder"]
    y_all = le.transform(df_sem[TARGET_COLUMN])
    class_names = list(le.classes_)
    dropout_idx = class_names.index("Dropout")

    # Recreate exact same held-out test split (random_state=42)
    X_adm_train, X_adm_test, y_train, y_test = train_test_split(
        df_sem[ADMISSION_FEATURES], y_all, test_size=0.20, stratify=y_all, random_state=42
    )
    X_sem_train, X_sem_test, _, _ = train_test_split(
        df_sem[SEMESTER_STAGE_FEATURES], y_all, test_size=0.20, stratify=y_all, random_state=42
    )

    y_pred_adm = adm_bundle["pipeline"].predict(X_adm_test)
    y_pred_sem = sem_bundle["pipeline"].predict(X_sem_test)

    # Audit fairness across Gender, Scholarship holder, and Displaced status
    audit_specs = [
        ("Gender", {1: "Male", 0: "Female"}),
        ("Scholarship holder", {1: "Scholarship Holder", 0: "Non-Scholarship"}),
        ("Displaced", {1: "Displaced / Outstation", 0: "Local Resident"}),
    ]

    fairness_report = {
        "evaluated_at": datetime.utcnow().isoformat(),
        "ethical_note": (
            "Sensitive attributes (e.g., Gender) are audited strictly to detect bias and ensure "
            "equitable support—never to deny academic or financial opportunities."
        ),
        "admission_stage": {},
        "semester_stage": {},
    }

    for col, mapping in audit_specs:
        fairness_report["admission_stage"][col] = compute_subgroup_fairness(
            X_adm_test, y_test, y_pred_adm, dropout_idx, col, mapping
        )
        fairness_report["semester_stage"][col] = compute_subgroup_fairness(
            X_sem_test, y_test, y_pred_sem, dropout_idx, col, mapping
        )

    fairness_path = os.path.join(SAVED_MODELS_DIR, "fairness_report.json")
    with open(fairness_path, "w", encoding="utf-8") as f:
        json.dump(fairness_report, f, indent=2)
    print(f"[SAVED] Fairness Audit Report -> {fairness_path}")

    # Unified comparison report
    best_s1 = adm_metrics["selected_model"]
    best_s2 = sem_metrics["selected_model"]
    s1_best_stats = adm_metrics["models"][best_s1]
    s2_best_stats = sem_metrics["models"][best_s2]

    comparison_report = {
        "generated_at": datetime.utcnow().isoformat(),
        "admission_stage": adm_metrics,
        "semester_stage": sem_metrics,
        "stage_improvement_delta": {
            "macro_f1_gain": round(s2_best_stats["test_macro_f1"] - s1_best_stats["test_macro_f1"], 4),
            "dropout_recall_gain": round(
                s2_best_stats["test_dropout_recall"] - s1_best_stats["test_dropout_recall"], 4
            ),
            "roc_auc_gain": round(s2_best_stats["test_roc_auc"] - s1_best_stats["test_roc_auc"], 4),
        },
    }
    comp_path = os.path.join(SAVED_MODELS_DIR, "model_comparison_report.json")
    with open(comp_path, "w", encoding="utf-8") as f:
        json.dump(comparison_report, f, indent=2)
    print(f"[SAVED] Unified Model Comparison Report -> {comp_path}")

    generate_evaluation_plots(adm_metrics, sem_metrics, fairness_report)
    print(f"[SAVED] Evaluation & Fairness Visuals -> {EVAL_IMG_DIR}")

    print("\n--- Stage 1 vs Stage 2 Best Model Summary ---")
    print(f"Stage 1 ({best_s1}): Macro-F1 = {s1_best_stats['test_macro_f1']:.4f} | Dropout Recall = {s1_best_stats['test_dropout_recall']:.4f} | ROC-AUC = {s1_best_stats['test_roc_auc']:.4f}")
    print(f"Stage 2 ({best_s2}): Macro-F1 = {s2_best_stats['test_macro_f1']:.4f} | Dropout Recall = {s2_best_stats['test_dropout_recall']:.4f} | ROC-AUC = {s2_best_stats['test_roc_auc']:.4f}")

    print("\n--- Fairness Audit (Semester-Stage Model - Gender) ---")
    for grp, stats in fairness_report["semester_stage"]["Gender"]["subgroups"].items():
        print(f"  {grp:<8} (n={stats['sample_size']}): Dropout Recall = {stats['dropout_recall_tpr']:.4f} | FPR = {stats['false_positive_rate']:.4f}")
    print(f"  Equal Opportunity Difference: {fairness_report['semester_stage']['Gender']['equal_opportunity_diff']:.4f}")


if __name__ == "__main__":
    main()
