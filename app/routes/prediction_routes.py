import csv
import io
from datetime import date, timedelta
import pandas as pd
from flask import Blueprint, Response, flash, redirect, render_template, request, url_for
from flask_login import current_user, login_required

from app.models.db_models import (
    Intervention,
    Prediction,
    ShapExplanation,
    Student,
    db,
    record_audit_log,
)
from app.services.intervention_engine import recommend_interventions
from app.services.ml_predictor import predictor_service
from app.services.shap_explainer import shap_service
from ml_pipeline.indian_schema_adapter import (
    BE_BRANCHES,
    INDIAN_ADMISSION_MODES,
    INDIAN_PROGRAMS,
    PREVIOUS_QUALIFICATIONS_INDIAN,
)

prediction_bp = Blueprint("prediction", __name__, url_prefix="/predict")

REQUIRED_CSV_COLUMNS = [
    "student_id",
    "program_name",
    "specialization",
    "academic_year",
    "age_at_enrollment",
    "gender",
    "admission_mode_indian",
    "entrance_rank",
    "prev_qual_score",
    "prev_qual_scale",
    "tuition_fees_up_to_date",
    "debtor",
    "scholarship_holder",
]


def _execute_and_store_prediction(student: Student, stage: str, mentor_name: str) -> Prediction:
    feat_dict = student.to_feature_dict()
    pred_res = predictor_service.predict(feat_dict, stage=stage)
    shap_res = shap_service.explain_instance(pred_res["input_df"], stage=stage, top_k=5)

    pred_row = Prediction(
        student_id=student.student_id,
        prediction_stage=stage,
        predicted_status=pred_res["predicted_status"],
        dropout_probability=pred_res["dropout_probability"],
        enrolled_probability=pred_res["enrolled_probability"],
        graduate_probability=pred_res["graduate_probability"],
        risk_category=pred_res["risk_category"],
        model_name=pred_res["model_name"],
    )
    db.session.add(pred_row)
    db.session.flush()

    for f_item in shap_res["top_factors"]:
        db.session.add(
            ShapExplanation(
                prediction_id=pred_row.prediction_id,
                feature_name=f_item["feature_name"],
                display_name=f_item["display_name"],
                feature_value=str(f_item["raw_value"]),
                readable_value=f_item["readable_value"],
                shap_value=f_item["shap_value"],
                contribution_direction=f_item["contribution_direction"],
                explanation_text=f_item["explanation_text"],
            )
        )

    recs = recommend_interventions(feat_dict, pred_res, shap_res)
    for rec in recs:
        db.session.add(
            Intervention(
                student_id=student.student_id,
                prediction_id=pred_row.prediction_id,
                risk_factor=rec["risk_factor"],
                recommended_action=rec["recommended_action"],
                priority=rec["priority"],
                assigned_mentor=mentor_name,
                intervention_status="Pending",
                follow_up_date=date.today() + timedelta(days=7),
            )
        )

    return pred_row


@prediction_bp.route("/admission", methods=["GET", "POST"])
@login_required
def predict_admission():
    if request.method == "POST":
        stu_id = request.form.get("student_id", "").strip().upper()
        if not stu_id:
            flash("Please provide a Student ID.", "danger")
            return redirect(url_for("prediction.predict_admission"))

        prog_name = request.form.get("program_name", "MCA").strip()
        be_branch = request.form.get("be_branch", "").strip() if prog_name == "BE" else None
        if prog_name == "BE" and not be_branch:
            flash("Please select the B.E. Engineering Branch.", "danger")
            return redirect(url_for("prediction.predict_admission"))

        adm_mode = request.form.get("admission_mode_indian", "KEA").strip()
        raw_rank = request.form.get("entrance_rank", "").strip()
        entrance_rank = int(raw_rank) if (adm_mode in ("KEA", "Other Govt Exams") and raw_rank) else None

        student = db.session.get(Student, stu_id)
        if not student:
            student = Student(student_id=stu_id)
            db.session.add(student)

        student.student_name = request.form.get("student_name", "").strip() or student.student_name or "Not Provided"
        student.academic_year = request.form.get("academic_year", "2026-27").strip()
        student.program_name = prog_name
        student.be_branch = be_branch
        student.specialization = request.form.get("specialization", "").strip() or "General"
        student.age_at_enrollment = int(request.form.get("age_at_enrollment", 21))
        student.gender = int(request.form.get("gender", 1))
        student.marital_status = int(request.form.get("marital_status", 1))
        student.admission_mode_indian = adm_mode
        student.entrance_rank = entrance_rank
        student.previous_qualification = int(request.form.get("previous_qualification", 40))
        student.prev_qual_score = float(request.form.get("prev_qual_score", 75.0))
        student.prev_qual_scale = request.form.get("prev_qual_scale", "percentage")
        student.tuition_fees_up_to_date = int(request.form.get("tuition_fees_up_to_date", 1))
        student.debtor = int(request.form.get("debtor", 0))
        student.scholarship_holder = int(request.form.get("scholarship_holder", 0))
        student.international = int(request.form.get("international", 0))

        db.session.flush()
        pred_row = _execute_and_store_prediction(student, stage="admission", mentor_name=current_user.full_name)
        record_audit_log(current_user.user_id, f"Ran Admission-stage prediction for '{stu_id}'.")
        db.session.commit()

        return redirect(url_for("prediction.prediction_result", prediction_id=pred_row.prediction_id))

    students = Student.query.order_by(Student.student_id.asc()).all()
    return render_template(
        "predict_admission.html",
        students=students,
        indian_programs=INDIAN_PROGRAMS,
        be_branches=BE_BRANCHES,
        admission_modes=INDIAN_ADMISSION_MODES,
        prev_quals=PREVIOUS_QUALIFICATIONS_INDIAN,
    )


@prediction_bp.route("/semester", methods=["GET", "POST"])
@login_required
def predict_semester():
    if request.method == "POST":
        stu_id = request.form.get("student_id", "").strip().upper()
        student = db.session.get(Student, stu_id)
        if not student:
            flash("Student ID not found. Register Admission details first or select an existing Student ID.", "danger")
            return redirect(url_for("prediction.predict_semester"))

        conducted = int(request.form.get("internal_exams_conducted", 3) or 0)
        attended = int(request.form.get("internal_exams_attended", 3) or 0)
        if attended > conducted:
            flash(
                f"Invalid input: Exams student attended ({attended}) cannot exceed internal exams conducted ({conducted}).",
                "danger",
            )
            return redirect(url_for("prediction.predict_semester", student_id=stu_id))

        student.has_semester_data = True
        student.internal_exams_conducted = conducted
        student.internal_exams_attended = attended
        student.internal_marks_pct = float(request.form.get("internal_marks_pct", 70.0) or 0.0)
        student.attendance_pct = float(request.form.get("attendance_pct", 80.0) or 0.0)
        student.sem_exam_score = float(request.form.get("sem_exam_score", 7.0) or 0.0)
        student.sem_exam_scale = request.form.get("sem_exam_scale", "cgpa")

        if "tuition_fees_up_to_date" in request.form:
            student.tuition_fees_up_to_date = int(request.form.get("tuition_fees_up_to_date"))
        if "debtor" in request.form:
            student.debtor = int(request.form.get("debtor"))

        db.session.flush()
        pred_row = _execute_and_store_prediction(student, stage="semester", mentor_name=current_user.full_name)
        record_audit_log(current_user.user_id, f"Ran Semester-stage prediction for '{stu_id}'.")
        db.session.commit()

        return redirect(url_for("prediction.prediction_result", prediction_id=pred_row.prediction_id))

    students = Student.query.order_by(Student.student_id.asc()).all()
    selected_id = request.args.get("student_id", "")
    return render_template("predict_semester.html", students=students, selected_id=selected_id)


@prediction_bp.route("/run/<student_id>/<stage>")
@login_required
def run_for_student(student_id, stage):
    student = db.session.get(Student, student_id)
    if not student or stage not in ("admission", "semester"):
        flash("Invalid student or prediction stage.", "danger")
        return redirect(url_for("main.student_records"))

    pred_row = _execute_and_store_prediction(student, stage=stage, mentor_name=current_user.full_name)
    record_audit_log(current_user.user_id, f"Ran {stage}-stage prediction for '{student_id}'.")
    db.session.commit()
    return redirect(url_for("prediction.prediction_result", prediction_id=pred_row.prediction_id))


@prediction_bp.route("/result/<int:prediction_id>")
@login_required
def prediction_result(prediction_id):
    prediction = db.session.get(Prediction, prediction_id)
    if not prediction:
        flash("Prediction record not found.", "danger")
        return redirect(url_for("main.dashboard"))

    student = prediction.student
    shap_items = prediction.shap_explanations.all()
    interventions = prediction.interventions.all()

    return render_template(
        "prediction_result.html",
        prediction=prediction,
        student=student,
        shap_items=shap_items,
        interventions=interventions,
    )


@prediction_bp.route("/shap/<int:prediction_id>")
@login_required
def shap_explanation(prediction_id):
    prediction = db.session.get(Prediction, prediction_id)
    if not prediction:
        flash("Prediction record not found.", "danger")
        return redirect(url_for("main.dashboard"))

    student = prediction.student
    feat_dict = student.to_feature_dict()
    df_input = predictor_service.prepare_dataframe(feat_dict, stage=prediction.prediction_stage)
    full_shap = shap_service.explain_instance(df_input, stage=prediction.prediction_stage, top_k=8)

    return render_template(
        "shap_explanation.html",
        prediction=prediction,
        student=student,
        shap_data=full_shap,
    )


@prediction_bp.route("/csv-upload", methods=["GET", "POST"])
@login_required
def csv_upload():
    preview_rows = []
    validation_errors = []
    processed_predictions = []

    if request.method == "POST":
        file = request.files.get("csv_file")
        stage = request.form.get("stage", "admission")

        if not file or not file.filename.endswith(".csv"):
            flash("Please upload a valid .csv file.", "danger")
            return redirect(url_for("prediction.csv_upload"))

        try:
            df = pd.read_csv(file)
            df.columns = [c.strip() for c in df.columns]
        except Exception as e:
            flash(f"Could not read CSV file: {e}", "danger")
            return redirect(url_for("prediction.csv_upload"))

        missing_cols = [c for c in REQUIRED_CSV_COLUMNS if c not in df.columns]
        if missing_cols:
            validation_errors.append(f"Missing required columns: {', '.join(missing_cols)}")
            return render_template(
                "csv_upload.html",
                validation_errors=validation_errors,
                preview_rows=[],
                processed_predictions=[],
            )

        preview_rows = df.head(10).to_dict(orient="records")

        for idx, row in df.iterrows():
            row_num = idx + 2
            stu_id = str(row.get("student_id", "")).strip().upper()
            if not stu_id or stu_id == "NAN":
                validation_errors.append(f"Row {row_num}: Missing student_id.")
                continue

            try:
                prog_name = str(row.get("program_name", "MCA")).strip()
                raw_branch = row.get("be_branch")
                be_branch = str(raw_branch).strip() if (prog_name == "BE" and pd.notna(raw_branch)) else None

                adm_mode = str(row.get("admission_mode_indian", "KEA")).strip()
                raw_rank = row.get("entrance_rank")
                rank_val = int(float(raw_rank)) if (adm_mode in ("KEA", "Other Govt Exams") and pd.notna(raw_rank)) else None

                conducted = int(row.get("internal_exams_conducted", 3) or 3)
                attended = int(row.get("internal_exams_attended", 3) or 3)
                if stage == "semester" and attended > conducted:
                    validation_errors.append(
                        f"Row {row_num} ({stu_id}): internal_exams_attended ({attended}) > internal_exams_conducted ({conducted})."
                    )
                    continue

                student = db.session.get(Student, stu_id)
                if not student:
                    student = Student(student_id=stu_id)
                    db.session.add(student)

                student.student_name = str(row.get("student_name", "Not Provided")).strip() if pd.notna(row.get("student_name")) else "Not Provided"
                student.program_name = prog_name
                student.be_branch = be_branch
                student.specialization = str(row.get("specialization", "General")).strip() if pd.notna(row.get("specialization")) else "General"
                student.academic_year = str(row.get("academic_year", "2026-27")).strip()
                student.age_at_enrollment = int(row["age_at_enrollment"])
                student.gender = int(row["gender"])
                student.admission_mode_indian = adm_mode
                student.entrance_rank = rank_val
                student.prev_qual_score = float(row["prev_qual_score"])
                student.prev_qual_scale = str(row.get("prev_qual_scale", "percentage")).strip().lower()
                student.tuition_fees_up_to_date = int(row["tuition_fees_up_to_date"])
                student.debtor = int(row["debtor"])
                student.scholarship_holder = int(row["scholarship_holder"])

                if stage == "semester" and "internal_marks_pct" in df.columns:
                    student.has_semester_data = True
                    student.internal_exams_conducted = conducted
                    student.internal_exams_attended = attended
                    student.internal_marks_pct = float(row.get("internal_marks_pct", 70.0))
                    student.attendance_pct = float(row.get("attendance_pct", 80.0))
                    student.sem_exam_score = float(row.get("sem_exam_score", 7.0))
                    student.sem_exam_scale = str(row.get("sem_exam_scale", "cgpa")).strip().lower()

                db.session.flush()
                pred = _execute_and_store_prediction(student, stage=stage, mentor_name=current_user.full_name)
                processed_predictions.append(pred)
            except Exception as row_err:
                validation_errors.append(f"Row {row_num} ({stu_id}): Invalid value ({row_err})")

        record_audit_log(current_user.user_id, f"Batch CSV upload processed {len(processed_predictions)} records ({stage} stage).")
        db.session.commit()
        processed_predictions.sort(key=lambda p: p.dropout_probability, reverse=True)
        flash(f"Successfully processed {len(processed_predictions)} student records!", "success")

    return render_template(
        "csv_upload.html",
        validation_errors=validation_errors,
        preview_rows=preview_rows,
        processed_predictions=processed_predictions,
    )


@prediction_bp.route("/csv-template")
@login_required
def download_csv_template():
    output = io.StringIO()
    writer = csv.writer(output)
    headers = [
        "student_id",
        "student_name",
        "program_name",
        "be_branch",
        "specialization",
        "academic_year",
        "age_at_enrollment",
        "gender",
        "admission_mode_indian",
        "entrance_rank",
        "prev_qual_score",
        "prev_qual_scale",
        "tuition_fees_up_to_date",
        "debtor",
        "scholarship_holder",
        "internal_exams_conducted",
        "internal_exams_attended",
        "internal_marks_pct",
        "attendance_pct",
        "sem_exam_score",
        "sem_exam_scale",
    ]
    writer.writerow(headers)
    writer.writerow(["STU-2026-101", "Rohan Kulkarni", "MCA", "", "Data Science & AI", "2026-27", 22, 1, "KEA", 4200, 74.5, "percentage", 0, 1, 0, 3, 2, 46.0, 64.0, 5.4, "cgpa"])
    writer.writerow(["STU-2026-102", "Sneha Rao", "BE", "AI & ML - Artificial Intelligence and Machine Learning", "Deep Learning", "2026-27", 19, 0, "Management Quota", "", 8.6, "cgpa", 1, 0, 1, 3, 3, 84.0, 91.0, 8.8, "cgpa"])

    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=student_batch_template_indian.csv"},
    )
