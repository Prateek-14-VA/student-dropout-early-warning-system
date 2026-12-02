import json
import os
import sys
from datetime import datetime
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline as SklearnPipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from xgboost import XGBClassifier

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, BASE_DIR)

from ml_pipeline.feature_mappings import SEMESTER_STAGE_FEATURES, TARGET_COLUMN

PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
SAVED_MODELS_DIR = os.path.join(BASE_DIR, "saved_models")
os.makedirs(SAVED_MODELS_DIR, exist_ok=True)

SEMESTER_CATEGORICAL_COLS = [
    "Marital status",
    "Application mode",
    "Course",
    "Daytime/evening attendance",
    "Previous qualification",
    "Nacionality",
    "Mother's qualification",
    "Father's qualification",
    "Mother's occupation",
    "Father's occupation",
    "Displaced",
    "Educational special needs",
    "Debtor",
    "Tuition fees up to date",
    "Gender",
    "Scholarship holder",
    "International",
]

SEMESTER_NUMERICAL_COLS = [
    "Application order",
    "Previous qualification (grade)",
    "Admission grade",
    "Age at enrollment",
    "Curricular units 1st sem (credited)",
    "Curricular units 1st sem (enrolled)",
    "Curricular units 1st sem (evaluations)",
    "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)",
    "Curricular units 1st sem (without evaluations)",
    "Unemployment rate",
    "Inflation rate",
    "GDP",
    "sem1_pass_ratio",
    "sem1_failed_units",
    "sem1_eval_ratio",
    "grade_drop",
]


def build_preprocessor() -> ColumnTransformer:
    """Create ColumnTransformer for numeric scaling and one-hot categorical encoding."""
    num_transformer = SklearnPipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_transformer = SklearnPipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_transformer, SEMESTER_NUMERICAL_COLS),
            ("cat", cat_transformer, SEMESTER_CATEGORICAL_COLS),
        ],
        remainder="drop",
    )


def get_candidate_models(random_state: int = 42) -> dict:
    """Define the three candidate classifiers from the synopsis."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1500,
            C=1.0,
            random_state=random_state,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=18,
            min_samples_split=4,
            min_samples_leaf=2,
            random_state=random_state,
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=250,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            eval_metric="mlogloss",
            random_state=random_state,
            n_jobs=-1,
        ),
    }


def main():
    print("=" * 75)
    print("PHASE 5: Training Semester-Stage Prediction Models (Model B)")
    print("=" * 75)

    data_path = os.path.join(PROCESSED_DIR, "semester_stage_clean.csv")
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Missing {data_path}. Please run Phase 3 first.")

    df = pd.read_csv(data_path)
    X = df[SEMESTER_STAGE_FEATURES].copy()
    y_raw = df[TARGET_COLUMN].copy()

    # Encode target labels alphabetically: 0 = Dropout, 1 = Enrolled, 2 = Graduate
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y_raw)
    class_names = list(label_encoder.classes_)
    dropout_idx = class_names.index("Dropout")

    # Stratified 80/20 Train-Test Split (same seed & stratification as Phase 4)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )
    print(f"Train samples: {len(X_train)} | Held-out Test samples: {len(X_test)}")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {
        "accuracy": "accuracy",
        "macro_f1": "f1_macro",
        "roc_auc_ovr": "roc_auc_ovr",
    }

    candidate_models = get_candidate_models(random_state=42)
    comparison_results = {}
    best_model_name = None
    best_cv_f1 = -1.0
    best_pipeline = None

    print("\nRunning Stratified 5-Fold Cross-Validation (with SMOTE inside folds)...")
    for name, clf in candidate_models.items():
        preprocessor = build_preprocessor()
        pipeline = ImbPipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("smote", SMOTE(random_state=42)),
                ("classifier", clf),
            ]
        )

        cv_scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
        )

        # Fit on full training split to evaluate on held-out test split
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        y_proba = pipeline.predict_proba(X_test)

        test_acc = accuracy_score(y_test, y_pred)
        test_macro_f1 = f1_score(y_test, y_pred, average="macro")
        test_dropout_recall = recall_score(
            y_test, y_pred, labels=[dropout_idx], average=None
        )[0]
        test_roc_auc = roc_auc_score(y_test, y_proba, multi_class="ovr", average="macro")
        cm = confusion_matrix(y_test, y_pred).tolist()

        cv_macro_f1_mean = float(np.mean(cv_scores["test_macro_f1"]))
        cv_macro_f1_std = float(np.std(cv_scores["test_macro_f1"]))

        comparison_results[name] = {
            "cv_macro_f1_mean": round(cv_macro_f1_mean, 4),
            "cv_macro_f1_std": round(cv_macro_f1_std, 4),
            "cv_accuracy_mean": round(float(np.mean(cv_scores["test_accuracy"])), 4),
            "cv_roc_auc_mean": round(float(np.mean(cv_scores["test_roc_auc_ovr"])), 4),
            "test_accuracy": round(float(test_acc), 4),
            "test_macro_f1": round(float(test_macro_f1), 4),
            "test_dropout_recall": round(float(test_dropout_recall), 4),
            "test_roc_auc": round(float(test_roc_auc), 4),
            "confusion_matrix": cm,
        }

        print(f"\n[{name}]")
        print(f"  5-Fold CV Macro-F1   : {cv_macro_f1_mean:.4f} (+/- {cv_macro_f1_std:.4f})")
        print(f"  Test Accuracy        : {test_acc:.4f}")
        print(f"  Test Macro-F1        : {test_macro_f1:.4f}")
        print(f"  Test Dropout Recall  : {test_dropout_recall:.4f}")
        print(f"  Test ROC-AUC (OvR)   : {test_roc_auc:.4f}")

        if cv_macro_f1_mean > best_cv_f1:
            best_cv_f1 = cv_macro_f1_mean
            best_model_name = name
            best_pipeline = pipeline

    print("\n" + "=" * 75)
    print(f"SELECTED BEST STAGE-2 MODEL: {best_model_name} (CV Macro-F1: {best_cv_f1:.4f})")
    print("=" * 75)

    y_best_pred = best_pipeline.predict(X_test)
    print("\nClassification Report on Held-Out Test Set:")
    print(classification_report(y_test, y_best_pred, target_names=class_names, digits=4))

    fitted_preprocessor = best_pipeline.named_steps["preprocessor"]
    transformed_feature_names = list(fitted_preprocessor.get_feature_names_out())

    model_artifact = {
        "stage": "semester",
        "model_name": best_model_name,
        "pipeline": best_pipeline,
        "label_encoder": label_encoder,
        "class_names": class_names,
        "raw_features": SEMESTER_STAGE_FEATURES,
        "numerical_cols": SEMESTER_NUMERICAL_COLS,
        "categorical_cols": SEMESTER_CATEGORICAL_COLS,
        "transformed_feature_names": transformed_feature_names,
        "trained_at": datetime.utcnow().isoformat(),
    }

    model_path = os.path.join(SAVED_MODELS_DIR, "semester_model.joblib")
    joblib.dump(model_artifact, model_path)
    print(f"[SAVED] Stage 2 Model Artifact -> {model_path}")

    metrics_payload = {
        "stage": "semester",
        "selected_model": best_model_name,
        "class_names": class_names,
        "evaluated_at": datetime.utcnow().isoformat(),
        "models": comparison_results,
    }
    metrics_path = os.path.join(SAVED_MODELS_DIR, "semester_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)
    print(f"[SAVED] Stage 2 Evaluation Metrics -> {metrics_path}")
    print("\nPhase 5 Semester-Stage Model Development Completed Successfully!")


if __name__ == "__main__":
    main()
