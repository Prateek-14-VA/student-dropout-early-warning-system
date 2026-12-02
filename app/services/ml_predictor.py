import os
import sys
from datetime import datetime
import joblib
import numpy as np
import pandas as pd

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from ml_pipeline.feature_mappings import ADMISSION_FEATURES, SEMESTER_STAGE_FEATURES

SAVED_MODELS_DIR = os.path.join(BASE_DIR, "saved_models")

# Documented Risk Thresholds (based on Dropout class probability)
LOW_RISK_MAX = 0.35       # < 35%  -> Low Risk
MEDIUM_RISK_MAX = 0.65    # 35% - 64.99% -> Medium Risk; >= 65% -> High Risk


def classify_risk_tier(dropout_prob: float) -> str:
    """Map estimated Dropout probability (0.0 - 1.0) to Low, Medium, or High Risk."""
    if dropout_prob < LOW_RISK_MAX:
        return "Low Risk"
    elif dropout_prob < MEDIUM_RISK_MAX:
        return "Medium Risk"
    return "High Risk"


class DropoutPredictorService:
    """Singleton-style service managing Stage 1 (Admission) and Stage 2 (Semester) models."""

    def __init__(self):
        self.admission_bundle = None
        self.semester_bundle = None

    def load_models(self):
        if self.admission_bundle is None:
            adm_path = os.path.join(SAVED_MODELS_DIR, "admission_model.joblib")
            self.admission_bundle = joblib.load(adm_path)
        if self.semester_bundle is None:
            sem_path = os.path.join(SAVED_MODELS_DIR, "semester_model.joblib")
            self.semester_bundle = joblib.load(sem_path)

    @staticmethod
    def compute_engineered_semester_features(record: dict) -> dict:
        """Compute derived Semester-1 features matching Phase 3 feature engineering."""
        data = dict(record)
        enrolled = float(data.get("Curricular units 1st sem (enrolled)", 0) or 0)
        approved = float(data.get("Curricular units 1st sem (approved)", 0) or 0)
        evals = float(data.get("Curricular units 1st sem (evaluations)", 0) or 0)
        sem1_grade = float(data.get("Curricular units 1st sem (grade)", 0) or 0)
        adm_grade = float(data.get("Admission grade", 0) or 0)

        data["sem1_pass_ratio"] = (approved / enrolled) if enrolled > 0 else 0.0
        data["sem1_failed_units"] = max(0.0, enrolled - approved)
        data["sem1_eval_ratio"] = (evals / enrolled) if enrolled > 0 else 0.0
        data["grade_drop"] = (adm_grade / 10.0) - sem1_grade
        return data

    def prepare_dataframe(self, student_data: dict, stage: str) -> pd.DataFrame:
        """Build a single-row DataFrame with exact column order expected by the pipeline."""
        if stage == "admission":
            row = {col: float(student_data[col]) for col in ADMISSION_FEATURES}
            return pd.DataFrame([row], columns=ADMISSION_FEATURES)
        elif stage == "semester":
            enriched = self.compute_engineered_semester_features(student_data)
            row = {col: float(enriched[col]) for col in SEMESTER_STAGE_FEATURES}
            return pd.DataFrame([row], columns=SEMESTER_STAGE_FEATURES)
        else:
            raise ValueError(f"Unsupported prediction stage: {stage}")

    def predict(self, student_data: dict, stage: str = "admission") -> dict:
        """
        Run prediction for 'admission' or 'semester' stage.
        Returns probabilities for Dropout, Enrolled, Graduate, risk category, and prepared DataFrame.
        """
        self.load_models()
        bundle = self.admission_bundle if stage == "admission" else self.semester_bundle
        pipeline = bundle["pipeline"]
        class_names = bundle["class_names"]

        df_input = self.prepare_dataframe(student_data, stage=stage)
        probs = pipeline.predict_proba(df_input)[0]
        pred_idx = int(np.argmax(probs))
        predicted_status = class_names[pred_idx]

        prob_map = {cls_name: float(probs[i]) for i, cls_name in enumerate(class_names)}
        dropout_prob = prob_map["Dropout"]
        enrolled_prob = prob_map["Enrolled"]
        graduate_prob = prob_map["Graduate"]

        return {
            "stage": stage,
            "model_name": bundle["model_name"],
            "predicted_status": predicted_status,
            "dropout_probability": round(dropout_prob, 4),
            "enrolled_probability": round(enrolled_prob, 4),
            "graduate_probability": round(graduate_prob, 4),
            "risk_percentage": round(dropout_prob * 100.0, 2),
            "risk_category": classify_risk_tier(dropout_prob),
            "prediction_date": datetime.utcnow(),
            "input_df": df_input,
        }


predictor_service = DropoutPredictorService()
