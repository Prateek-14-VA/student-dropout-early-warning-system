import json
import os
from datetime import date, timedelta

from app import create_app
from app.models.db_models import (
    Intervention,
    ModelMetric,
    Prediction,
    ShapExplanation,
    Student,
    User,
    db,
    record_audit_log,
)
from app.services.intervention_engine import recommend_interventions
from app.services.ml_predictor import predictor_service
from app.services.shap_explainer import shap_service

BASE_DIR = os.path.abspath(os.path.dirname(__file__))


def sync_model_metrics():
    ModelMetric.query.delete()
    for filename in ("admission_metrics.json", "semester_metrics.json"):
        path = os.path.join(BASE_DIR, "saved_models", filename)
        if not os.path.exists(path):
            continue
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        stage = payload["stage"]
        selected = payload["selected_model"]
        for m_name, stats in payload["models"].items():
            db.session.add(
                ModelMetric(
                    model_name=m_name,
                    prediction_stage=stage,
                    accuracy=stats["test_accuracy"],
                    macro_f1=stats["test_macro_f1"],
                    dropout_recall=stats["test_dropout_recall"],
                    roc_auc=stats["test_roc_auc"],
                    is_selected=(m_name == selected),
                )
            )
    db.session.commit()


def seed_default_users():
    if User.query.count() > 0:
        return
    users = [
        ("admin", "System Administrator", "Admin@123", "Admin", "MCA"),
        ("hod_mca", "Prof. Sumit Singha Chowdhury (HoD)", "Hod@123", "HoD", "MCA"),
        ("mentor_1", "Dr. Ananya Sharma (Faculty Mentor)", "Mentor@123", "Mentor", "MCA"),
    ]
    for uname, fname, pwd, role, dept in users:
        u = User(username=uname, full_name=fname, role=role, department=dept)
        u.set_password(pwd)
        db.session.add(u)
    db.session.commit()


def seed_sample_students():
    if Student.query.count() > 0:
        return

    samples = [
        ("STU-2026-001", "Aarav Kulkarni", "MCA", None, "Data Science & AI", 22, 1, "KEA", 4850, 74.0, "percentage", 0, 1, 0, True, 3, 2, 44.0, 62.0, 5.2, "cgpa"),
        ("STU-2026-002", "Diya Shetty", "BE", "CSE - Computer Science and Engineering", "Full Stack Systems", 19, 0, "KEA", 2150, 88.5, "percentage", 1, 0, 1, True, 3, 3, 86.0, 92.0, 8.9, "cgpa"),
        ("STU-2026-003", "Karthik Gowda", "MBA", None, "Finance", 23, 1, "Management Quota", None, 63.0, "percentage", 0, 1, 0, True, 3, 1, 38.0, 58.0, 48.0, "percentage"),
        ("STU-2026-004", "Rohan Hegde", "BCA", None, "Cloud Computing", 20, 1, "Other Govt Exams", 14200, 7.6, "cgpa", 1, 0, 0, True, 3, 3, 75.0, 84.0, 7.8, "cgpa"),
        ("STU-2026-005", "Meghana Joshi", "BCom", None, "Accounting & Taxation", 19, 0, "KEA", 6300, 71.0, "percentage", 1, 0, 1, True, 3, 3, 79.0, 88.0, 7.9, "cgpa"),
        ("STU-2026-006", "Nikhil Verma", "MCom", None, "Banking & Finance", 22, 1, "Management Quota", None, 59.0, "percentage", 0, 0, 0, False, 3, 3, 0.0, 0.0, 0.0, "cgpa"),
        ("STU-2026-007", "Anusha Bhat", "BE", "AI & ML - Artificial Intelligence and Machine Learning", "Computer Vision", 19, 0, "Other Govt Exams", 8900, 82.0, "percentage", 1, 0, 1, True, 3, 3, 81.0, 90.0, 8.4, "cgpa"),
        ("STU-2026-008", "Kavya Menon", "BSc", None, "Data Science & Statistics", 20, 0, "Management Quota", None, 68.0, "percentage", 1, 0, 0, False, 3, 3, 0.0, 0.0, 0.0, "cgpa"),
    ]

    for row in samples:
        (
            stu_id, stu_name, prog, branch, spec, age, gen, mode, rank, p_score, p_scale,
            fees, debt, schol, has_sem, cond, att_ex, int_pct, att_pct, s_score, s_scale
        ) = row

        student = Student(
            student_id=stu_id,
            student_name=stu_name,
            academic_year="2026-27",
            program_name=prog,
            be_branch=branch,
            specialization=spec,
            age_at_enrollment=age,
            gender=gen,
            admission_mode_indian=mode,
            entrance_rank=rank,
            prev_qual_score=p_score,
            prev_qual_scale=p_scale,
            tuition_fees_up_to_date=fees,
            debtor=debt,
            scholarship_holder=schol,
            has_semester_data=has_sem,
            internal_exams_conducted=cond,
            internal_exams_attended=att_ex,
            internal_marks_pct=int_pct,
            attendance_pct=att_pct,
            sem_exam_score=s_score,
            sem_exam_scale=s_scale,
        )
        db.session.add(student)
        db.session.flush()

        feat_dict = student.to_feature_dict()
        adm_res = predictor_service.predict(feat_dict, stage="admission")
        adm_shap = shap_service.explain_instance(adm_res["input_df"], stage="admission", top_k=5)

        adm_pred = Prediction(
            student_id=stu_id,
            prediction_stage="admission",
            predicted_status=adm_res["predicted_status"],
            dropout_probability=adm_res["dropout_probability"],
            enrolled_probability=adm_res["enrolled_probability"],
            graduate_probability=adm_res["graduate_probability"],
            risk_category=adm_res["risk_category"],
            model_name=adm_res["model_name"],
        )
        db.session.add(adm_pred)
        db.session.flush()

        for f_item in adm_shap["top_factors"]:
            db.session.add(
                ShapExplanation(
                    prediction_id=adm_pred.prediction_id,
                    feature_name=f_item["feature_name"],
                    display_name=f_item["display_name"],
                    feature_value=str(f_item["raw_value"]),
                    readable_value=f_item["readable_value"],
                    shap_value=f_item["shap_value"],
                    contribution_direction=f_item["contribution_direction"],
                    explanation_text=f_item["explanation_text"],
                )
            )

        active_pred, active_res, active_shap = adm_pred, adm_res, adm_shap

        if has_sem:
            sem_res = predictor_service.predict(feat_dict, stage="semester")
            sem_shap = shap_service.explain_instance(sem_res["input_df"], stage="semester", top_k=5)
            sem_pred = Prediction(
                student_id=stu_id,
                prediction_stage="semester",
                predicted_status=sem_res["predicted_status"],
                dropout_probability=sem_res["dropout_probability"],
                enrolled_probability=sem_res["enrolled_probability"],
                graduate_probability=sem_res["graduate_probability"],
                risk_category=sem_res["risk_category"],
                model_name=sem_res["model_name"],
            )
            db.session.add(sem_pred)
            db.session.flush()

            for f_item in sem_shap["top_factors"]:
                db.session.add(
                    ShapExplanation(
                        prediction_id=sem_pred.prediction_id,
                        feature_name=f_item["feature_name"],
                        display_name=f_item["display_name"],
                        feature_value=str(f_item["raw_value"]),
                        readable_value=f_item["readable_value"],
                        shap_value=f_item["shap_value"],
                        contribution_direction=f_item["contribution_direction"],
                        explanation_text=f_item["explanation_text"],
                    )
                )
            active_pred, active_res, active_shap = sem_pred, sem_res, sem_shap

        recs = recommend_interventions(feat_dict, active_res, active_shap)
        for rec in recs:
            db.session.add(
                Intervention(
                    student_id=stu_id,
                    prediction_id=active_pred.prediction_id,
                    risk_factor=rec["risk_factor"],
                    recommended_action=rec["recommended_action"],
                    priority=rec["priority"],
                    assigned_mentor="Dr. Ananya Sharma (Faculty Mentor)",
                    intervention_status="Pending",
                    follow_up_date=date.today() + timedelta(days=7),
                )
            )

    record_audit_log(1, "Rebuilt database with BCom, BE Branches & manual specialization.")
    db.session.commit()
    print("[OK] Database initialized with BCom, 17 BE Branches & manual specialization!")


if __name__ == "__main__":
    for p in ("dropout_ews.db", os.path.join("instance", "dropout_ews.db")):
        full_p = os.path.join(BASE_DIR, p)
        if os.path.exists(full_p):
            os.remove(full_p)
    app = create_app("development")
    with app.app_context():
        db.create_all()
        sync_model_metrics()
        seed_default_users()
        seed_sample_students()
