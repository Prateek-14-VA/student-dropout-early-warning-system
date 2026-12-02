import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, BASE_DIR)

from ml_pipeline.feature_mappings import ADMISSION_FEATURES, SEMESTER_STAGE_FEATURES
from app.services.ml_predictor import predictor_service
from app.services.shap_explainer import shap_service
from app.services.intervention_engine import recommend_interventions

SHAP_IMG_DIR = os.path.join(BASE_DIR, "app", "static", "img", "shap")
os.makedirs(SHAP_IMG_DIR, exist_ok=True)


def compute_and_plot_global_shap(stage: str, csv_file: str, feature_cols: list, out_filename: str, title: str):
    """Compute mean |SHAP| across a representative sample and save horizontal bar chart."""
    df = pd.read_csv(os.path.join(BASE_DIR, "data", "processed", csv_file))
    sample_df = df[feature_cols].sample(n=120, random_state=42)

    agg_importances = {}
    for _, row in sample_df.iterrows():
        row_df = pd.DataFrame([row.to_dict()], columns=feature_cols)
        exp = shap_service.explain_instance(row_df, stage=stage, top_k=10)
        for item in exp["all_factors"]:
            dname = item["display_name"]
            agg_importances[dname] = agg_importances.get(dname, 0.0) + item["abs_shap"]

    # Average across the 120 sample students and sort top 12
    for k in agg_importances:
        agg_importances[k] /= len(sample_df)

    top12 = sorted(agg_importances.items(), key=lambda x: x[1], reverse=True)[:12][::-1]
    labels = [x[0] for x in top12]
    vals = [x[1] for x in top12]

    fig, ax = plt.subplots(figsize=(9, 5))
    color = "#0d6efd" if stage == "admission" else "#198754"
    ax.barh(labels, vals, color=color, edgecolor="black", linewidth=0.6)
    ax.set_title(title, fontweight="bold", pad=10)
    ax.set_xlabel("Mean |SHAP Value| (Impact on Dropout Log-Odds / Probability)")
    plt.tight_layout()
    out_path = os.path.join(SHAP_IMG_DIR, out_filename)
    plt.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"[SAVED] Global SHAP Chart -> {out_path}")


def main():
    print("=" * 75)
    print("PHASE 7: SHAP Explainability & Intervention Engine Verification")
    print("=" * 75)

    compute_and_plot_global_shap(
        stage="admission",
        csv_file="admission_stage_clean.csv",
        feature_cols=ADMISSION_FEATURES,
        out_filename="global_shap_admission.png",
        title="Global SHAP Feature Importance - Stage 1 (Admission Model)",
    )

    compute_and_plot_global_shap(
        stage="semester",
        csv_file="semester_stage_clean.csv",
        feature_cols=SEMESTER_STAGE_FEATURES,
        out_filename="global_shap_semester.png",
        title="Global SHAP Feature Importance - Stage 2 (Semester-1 Model)",
    )

    # Test single-student end-to-end prediction + SHAP + interventions on a Dropout test case
    df_sem = pd.read_csv(os.path.join(BASE_DIR, "data", "processed", "semester_stage_clean.csv"))
    dropout_sample = df_sem[df_sem["Target"] == "Dropout"].iloc[0].to_dict()

    pred = predictor_service.predict(dropout_sample, stage="semester")
    shap_exp = shap_service.explain_instance(pred["input_df"], stage="semester", top_k=5)
    actions = recommend_interventions(dropout_sample, pred, shap_exp)

    print("\n--- Sample Individual Student Prediction & SHAP Audit ---")
    print(f"Predicted Status    : {pred['predicted_status']} ({pred['risk_category']})")
    print(f"Dropout Probability : {pred['risk_percentage']}% (Enrolled: {pred['enrolled_probability']*100:.1f}%, Graduate: {pred['graduate_probability']*100:.1f}%)")
    print("\nTop 5 SHAP Contributing Factors:")
    for idx, f in enumerate(shap_exp["top_factors"], 1):
        print(f"  {idx}. {f['explanation_text']} [SHAP: {f['shap_value']:+.4f}]")

    print("\nRecommended Interventions:")
    for idx, act in enumerate(actions, 1):
        print(f"  {idx}. [{act['priority']}] {act['risk_factor']} -> {act['recommended_action']}")

    print("\nPhase 7 SHAP & Intervention Services Verified Successfully!")


if __name__ == "__main__":
    main()
