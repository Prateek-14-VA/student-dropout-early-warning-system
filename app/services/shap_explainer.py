import json
import os
import sys
import tempfile
import numpy as np
import pandas as pd
import shap
from xgboost import XGBClassifier

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from ml_pipeline.feature_mappings import (
    ADMISSION_FEATURES,
    SEMESTER_STAGE_FEATURES,
    CATEGORY_LABELS,
    FEATURE_DISPLAY_NAMES,
)
from app.services.ml_predictor import predictor_service


def format_readable_value(feature_name: str, raw_val) -> str:
    """Convert numeric category codes or floats into human-readable display values."""
    if feature_name in CATEGORY_LABELS:
        try:
            code = int(round(float(raw_val)))
            return CATEGORY_LABELS[feature_name].get(code, str(code))
        except Exception:
            return str(raw_val)

    if feature_name in ("sem1_pass_ratio", "sem1_eval_ratio"):
        return f"{float(raw_val) * 100:.1f}%"

    try:
        fval = float(raw_val)
        return f"{int(fval)}" if fval.is_integer() else f"{fval:.2f}"
    except Exception:
        return str(raw_val)


def generate_plain_english_reason(feature_name: str, raw_val, shap_val: float) -> str:
    """Generate a mentor-friendly sentence explaining how a feature affected Dropout risk."""
    display_name = FEATURE_DISPLAY_NAMES.get(feature_name, feature_name)
    readable_val = format_readable_value(feature_name, raw_val)
    increases_risk = shap_val > 0

    if feature_name == "Tuition fees up to date":
        if int(round(float(raw_val))) == 0:
            return "Unpaid tuition fees strongly increased the estimated dropout risk."
        return "Up-to-date tuition fee payments helped lower the estimated dropout risk."

    if feature_name == "Debtor":
        if int(round(float(raw_val))) == 1:
            return "Active fee debtor status contributed to higher dropout risk."
        return "Having no pending fee debt reduced dropout risk."

    if feature_name == "Scholarship holder":
        if int(round(float(raw_val))) == 1:
            return "Receiving a scholarship acted as a protective factor against dropout."
        return "Lack of scholarship support slightly increased financial vulnerability."

    if feature_name in ("sem1_pass_ratio", "Curricular units 1st sem (approved)"):
        if increases_risk:
            return f"Low 1st-semester course completion ({display_name}: {readable_val}) increased dropout risk."
        return f"Strong 1st-semester course completion ({display_name}: {readable_val}) reduced dropout risk."

    if feature_name == "Curricular units 1st sem (grade)":
        if increases_risk:
            return f"Low 1st-semester grade average ({readable_val}/20) contributed to dropout risk."
        return f"Solid 1st-semester grade average ({readable_val}/20) supported retention."

    if feature_name == "sem1_failed_units":
        if increases_risk:
            return f"Failing {readable_val} subject(s) in Semester 1 increased academic risk."
        return "Zero or minimal failed subjects in Semester 1 lowered dropout risk."

    if feature_name == "Age at enrollment":
        if increases_risk:
            return f"Higher age at admission ({readable_val} years) was associated with elevated dropout risk."
        return f"Typical entry age ({readable_val} years) was associated with lower dropout risk."

    direction_phrase = "increased estimated dropout risk" if increases_risk else "decreased estimated dropout risk"
    return f"{display_name} ({readable_val}) {direction_phrase}."


def _build_xgb_tree_explainer(xgb_clf: XGBClassifier):
    """
    Work around XGBoost >=2.1 vector base_score string ('[0E0,0E0,0E0]')
    incompatible with SHAP 0.46 TreeExplainer parser.
    """
    booster = xgb_clf.get_booster()
    config = json.loads(booster.save_config())
    base_score_str = config["learner"]["learner_model_param"]["base_score"]
    if isinstance(base_score_str, str) and base_score_str.startswith("["):
        vals = [float(x) for x in base_score_str.strip("[]").split(",")]
        config["learner"]["learner_model_param"]["base_score"] = str(float(np.mean(vals)))
        with tempfile.NamedTemporaryFile(suffix=".ubj", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            booster.save_model(tmp_path)
            patched_clf = XGBClassifier()
            patched_clf.load_model(tmp_path)
            patched_clf.get_booster().load_config(json.dumps(config))
            return shap.TreeExplainer(patched_clf)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
    return shap.TreeExplainer(xgb_clf)


class ShapExplainerService:
    """Computes per-student SHAP explanations mapped back to original features."""

    def __init__(self):
        self._explainers = {}

    def _get_explainer(self, stage: str):
        predictor_service.load_models()
        if stage in self._explainers:
            return self._explainers[stage]

        bundle = (
            predictor_service.admission_bundle
            if stage == "admission"
            else predictor_service.semester_bundle
        )
        pipeline = bundle["pipeline"]
        preprocessor = pipeline.named_steps["preprocessor"]
        classifier = pipeline.named_steps["classifier"]

        bg_file = (
            "admission_stage_clean.csv" if stage == "admission" else "semester_stage_clean.csv"
        )
        bg_path = os.path.join(BASE_DIR, "data", "processed", bg_file)
        df_bg = pd.read_csv(bg_path)[bundle["raw_features"]].sample(n=100, random_state=42)
        X_bg_transformed = preprocessor.transform(df_bg)

        model_name = bundle["model_name"]
        if model_name == "XGBoost":
            try:
                explainer = _build_xgb_tree_explainer(classifier)
            except Exception:
                explainer = shap.Explainer(classifier.predict_proba, X_bg_transformed)
        elif model_name == "Random Forest":
            explainer = shap.TreeExplainer(classifier)
        else:
            explainer = shap.LinearExplainer(classifier, X_bg_transformed)

        self._explainers[stage] = (explainer, preprocessor, bundle)
        return self._explainers[stage]

    def explain_instance(self, df_input: pd.DataFrame, stage: str = "admission", top_k: int = 5) -> dict:
        """
        Compute SHAP values for the 'Dropout' class (index 0) and aggregate one-hot
        columns back to original feature names.
        """
        explainer, preprocessor, bundle = self._get_explainer(stage)
        class_names = bundle["class_names"]
        dropout_idx = class_names.index("Dropout")
        raw_features = bundle["raw_features"]
        transformed_names = bundle["transformed_feature_names"]

        X_trans = preprocessor.transform(df_input)

        if hasattr(explainer, "shap_values"):
            shap_vals_raw = explainer.shap_values(X_trans)
            if isinstance(shap_vals_raw, list):
                dropout_shap = np.array(shap_vals_raw[dropout_idx])[0]
            else:
                arr = np.array(shap_vals_raw)
                if arr.ndim == 3:
                    dropout_shap = arr[0, :, dropout_idx]
                else:
                    dropout_shap = arr[0]

            expected_val = getattr(explainer, "expected_value", 0.0)
            if isinstance(expected_val, (list, np.ndarray)):
                base_value = float(np.array(expected_val).flatten()[dropout_idx])
            else:
                base_value = float(expected_val)
        else:
            exp_obj = explainer(X_trans)
            dropout_shap = np.array(exp_obj.values)[0, :, dropout_idx]
            base_vals = np.array(exp_obj.base_values)
            base_value = float(base_vals[0, dropout_idx] if base_vals.ndim == 2 else base_vals[dropout_idx])

        # Aggregate transformed (num__ / cat__) SHAP contributions back to original raw features
        aggregated_shap = {feat: 0.0 for feat in raw_features}
        for t_name, s_val in zip(transformed_names, dropout_shap):
            clean = t_name.replace("num__", "").replace("cat__", "")
            matched_feat = None
            for rf in sorted(raw_features, key=len, reverse=True):
                if clean == rf or clean.startswith(rf + "_"):
                    matched_feat = rf
                    break
            if matched_feat:
                aggregated_shap[matched_feat] += float(s_val)

        records = []
        raw_row = df_input.iloc[0].to_dict()
        for feat in raw_features:
            s_val = aggregated_shap[feat]
            r_val = raw_row[feat]
            records.append(
                {
                    "feature_name": feat,
                    "display_name": FEATURE_DISPLAY_NAMES.get(feat, feat),
                    "raw_value": float(r_val),
                    "readable_value": format_readable_value(feat, r_val),
                    "shap_value": round(s_val, 5),
                    "abs_shap": abs(s_val),
                    "contribution_direction": "Increases Risk" if s_val > 0 else "Decreases Risk",
                    "explanation_text": generate_plain_english_reason(feat, r_val, s_val),
                }
            )

        records_sorted = sorted(records, key=lambda x: x["abs_shap"], reverse=True)
        top_factors = records_sorted[:top_k]
        risk_increasing = [r for r in records_sorted if r["shap_value"] > 0][:5]
        risk_decreasing = [r for r in records_sorted if r["shap_value"] < 0][:5]

        return {
            "base_value": round(base_value, 5),
            "top_factors": top_factors,
            "risk_increasing": risk_increasing,
            "risk_decreasing": risk_decreasing,
            "all_factors": records_sorted,
        }


shap_service = ShapExplainerService()
