import json
import os
import pandas as pd
from flask import Blueprint, Response, flash, redirect, render_template, request, send_file, url_for
from flask_login import current_user, login_required

from app.models.db_models import (
    Intervention,
    ModelMetric,
    Prediction,
    ShapExplanation,
    Student,
    db,
    record_audit_log,
)
from app.services.report_generator import generate_predictions_csv, generate_student_pdf_report
from ml_pipeline.indian_schema_adapter import (
    BE_BRANCHES,
    INDIAN_ADMISSION_MODES,
    INDIAN_PROGRAMS,
    PREVIOUS_QUALIFICATIONS_INDIAN,
)

main_bp = Blueprint("main", __name__)
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def _get_filtered_students(args):
    program_filter = args.get("program_name", "").strip()
    year_filter = args.get("academic_year", "").strip()
    stage_filter = args.get("stage", "").strip()
    risk_filter = args.get("risk_category", "").strip()

    query = Student.query
    if program_filter:
        query = query.filter(Student.program_name == program_filter)
    if year_filter:
        query = query.filter(Student.academic_year == year_filter)

    students = query.order_by(Student.student_id.asc()).all()

    filtered = []
    for stu in students:
        pred = stu.latest_prediction
        if stage_filter and (not pred or pred.prediction_stage != stage_filter):
            continue
        if risk_filter and (not pred or pred.risk_category != risk_filter):
            continue
        filtered.append(stu)

    return filtered


@main_bp.route("/")
def index():
    if current_user.is_authenticated:
        return redirect(url_for("main.dashboard"))
    return redirect(url_for("auth.login"))


@main_bp.route("/dashboard")
@login_required
def dashboard():
    if current_user.role == "Mentor":
        return redirect(url_for("main.mentor_dashboard"))

    students = _get_filtered_students(request.args)
    total_students = len(students)

    high_risk = medium_risk = low_risk = 0
    pred_dropout = pred_enrolled = pred_graduate = 0
    adm_risks = []
    sem_risks = []

    for stu in students:
        pred = stu.latest_prediction
        if pred:
            if pred.risk_category == "High Risk":
                high_risk += 1
            elif pred.risk_category == "Medium Risk":
                medium_risk += 1
            else:
                low_risk += 1

            if pred.predicted_status == "Dropout":
                pred_dropout += 1
            elif pred.predicted_status == "Enrolled":
                pred_enrolled += 1
            else:
                pred_graduate += 1

        adm_p = Prediction.query.filter_by(student_id=stu.student_id, prediction_stage="admission").first()
        sem_p = Prediction.query.filter_by(student_id=stu.student_id, prediction_stage="semester").first()
        if adm_p:
            adm_risks.append(adm_p.dropout_probability * 100)
        if sem_p:
            sem_risks.append(sem_p.dropout_probability * 100)

    int_counts = {
        "Pending": Intervention.query.filter_by(intervention_status="Pending").count(),
        "In Progress": Intervention.query.filter_by(intervention_status="In Progress").count(),
        "Completed": Intervention.query.filter_by(intervention_status="Completed").count(),
        "Escalated": Intervention.query.filter_by(intervention_status="Escalated").count(),
    }

    shap_top_query = (
        db.session.query(
            ShapExplanation.display_name,
            db.func.avg(ShapExplanation.shap_value).label("avg_shap"),
            db.func.count(ShapExplanation.explanation_id).label("freq"),
        )
        .filter(ShapExplanation.shap_value > 0)
        .group_by(ShapExplanation.display_name)
        .order_by(db.desc("freq"))
        .limit(6)
        .all()
    )

    chart_payload = {
        "risk_distribution": {
            "labels": ["High Risk", "Medium Risk", "Low Risk"],
            "values": [high_risk, medium_risk, low_risk],
        },
        "predicted_outcomes": {
            "labels": ["Dropout", "Enrolled", "Graduate"],
            "values": [pred_dropout, pred_enrolled, pred_graduate],
        },
        "stage_comparison": {
            "labels": ["Admission Stage Avg Risk (%)", "Semester Stage Avg Risk (%)"],
            "values": [
                round(sum(adm_risks) / len(adm_risks), 2) if adm_risks else 0,
                round(sum(sem_risks) / len(sem_risks), 2) if sem_risks else 0,
            ],
        },
        "intervention_status": {
            "labels": list(int_counts.keys()),
            "values": list(int_counts.values()),
        },
        "top_shap_factors": {
            "labels": [row[0] for row in shap_top_query],
            "counts": [int(row[2]) for row in shap_top_query],
        },
    }

    years = [r[0] for r in db.session.query(Student.academic_year).distinct().all()]

    return render_template(
        "dashboard_admin.html",
        total_students=total_students,
        high_risk=high_risk,
        medium_risk=medium_risk,
        low_risk=low_risk,
        pred_dropout=pred_dropout,
        pred_enrolled=pred_enrolled,
        pred_graduate=pred_graduate,
        chart_payload=chart_payload,
        indian_programs=INDIAN_PROGRAMS,
        years=years,
        filters=request.args,
    )


@main_bp.route("/mentor-dashboard")
@login_required
def mentor_dashboard():
    all_students = Student.query.all()
    high_risk_students = [
        s for s in all_students if s.latest_prediction and s.latest_prediction.risk_category == "High Risk"
    ]
    high_risk_students.sort(key=lambda s: s.latest_prediction.dropout_probability, reverse=True)

    pending_interventions = (
        Intervention.query.filter(Intervention.intervention_status.in_(["Pending", "In Progress", "Escalated"]))
        .order_by(Intervention.follow_up_date.asc())
        .all()
    )
    completed_count = Intervention.query.filter_by(intervention_status="Completed").count()

    return render_template(
        "dashboard_mentor.html",
        high_risk_students=high_risk_students,
        pending_interventions=pending_interventions,
        completed_count=completed_count,
        total_students=len(all_students),
    )


@main_bp.route("/students/register", methods=["GET", "POST"])
@login_required
def student_register():
    if request.method == "POST":
        stu_id = request.form.get("student_id", "").strip().upper()
        if not stu_id:
            flash("Student ID is required (e.g., STU-2026-020).", "danger")
            return redirect(url_for("main.student_register"))

        if db.session.get(Student, stu_id):
            flash(f"Student ID '{stu_id}' already exists. Open their profile to edit or predict.", "warning")
            return redirect(url_for("main.student_profile", student_id=stu_id))

        prog_name = request.form.get("program_name", "MCA").strip()
        be_branch = request.form.get("be_branch", "").strip() if prog_name == "BE" else None
        if prog_name == "BE" and not be_branch:
            flash("Please select the B.E. Engineering Branch.", "danger")
            return redirect(url_for("main.student_register"))

        adm_mode = request.form.get("admission_mode_indian", "KEA").strip()
        raw_rank = request.form.get("entrance_rank", "").strip()
        entrance_rank = int(raw_rank) if (adm_mode in ("KEA", "Other Govt Exams") and raw_rank) else None

        has_sem = request.form.get("include_semester") == "1"
        conducted = int(request.form.get("internal_exams_conducted", 3) or 0)
        attended = int(request.form.get("internal_exams_attended", 3) or 0)

        if has_sem and attended > conducted:
            flash(
                f"Invalid input: Exams student attended ({attended}) cannot exceed internal exams conducted ({conducted}).",
                "danger",
            )
            return redirect(url_for("main.student_register"))

        student = Student(
            student_id=stu_id,
            student_name=request.form.get("student_name", "").strip() or "Not Provided",
            academic_year=request.form.get("academic_year", "2026-27").strip(),
            program_name=prog_name,
            be_branch=be_branch,
            specialization=request.form.get("specialization", "").strip() or "General",
            age_at_enrollment=int(request.form.get("age_at_enrollment", 21)),
            gender=int(request.form.get("gender", 1)),
            marital_status=int(request.form.get("marital_status", 1)),
            admission_mode_indian=adm_mode,
            entrance_rank=entrance_rank,
            previous_qualification=int(request.form.get("previous_qualification", 40)),
            prev_qual_score=float(request.form.get("prev_qual_score", 75.0)),
            prev_qual_scale=request.form.get("prev_qual_scale", "percentage"),
            tuition_fees_up_to_date=int(request.form.get("tuition_fees_up_to_date", 1)),
            debtor=int(request.form.get("debtor", 0)),
            scholarship_holder=int(request.form.get("scholarship_holder", 0)),
            international=int(request.form.get("international", 0)),
            has_semester_data=has_sem,
            internal_exams_conducted=conducted,
            internal_exams_attended=attended,
            internal_marks_pct=float(request.form.get("internal_marks_pct", 72.0) or 0.0),
            attendance_pct=float(request.form.get("attendance_pct", 82.0) or 0.0),
            sem_exam_score=float(request.form.get("sem_exam_score", 7.2) or 0.0),
            sem_exam_scale=request.form.get("sem_exam_scale", "cgpa"),
        )
        db.session.add(student)
        record_audit_log(current_user.user_id, f"Registered student '{stu_id}' ({student.program_name}).")
        db.session.commit()

        flash(f"Student '{stu_id}' registered! Generating prediction...", "success")
        target_stage = "semester" if has_sem else "admission"
        return redirect(url_for("prediction.run_for_student", student_id=stu_id, stage=target_stage))

    return render_template(
        "student_register.html",
        indian_programs=INDIAN_PROGRAMS,
        be_branches=BE_BRANCHES,
        admission_modes=INDIAN_ADMISSION_MODES,
        prev_quals=PREVIOUS_QUALIFICATIONS_INDIAN,
    )


@main_bp.route("/students")
@login_required
def student_records():
    students = _get_filtered_students(request.args)
    return render_template(
        "student_records.html",
        students=students,
        indian_programs=INDIAN_PROGRAMS,
        filters=request.args,
    )


@main_bp.route("/students/high-risk")
@login_required
def high_risk_list():
    students = Student.query.all()
    ranked = [
        s for s in students if s.latest_prediction and s.latest_prediction.risk_category in ("High Risk", "Medium Risk")
    ]
    ranked.sort(key=lambda s: s.latest_prediction.dropout_probability, reverse=True)
    return render_template("high_risk_list.html", students=ranked)


@main_bp.route("/students/<student_id>", methods=["GET", "POST"])
@login_required
def student_profile(student_id):
    student = db.session.get(Student, student_id)
    if not student:
        flash(f"Student '{student_id}' not found.", "danger")
        return redirect(url_for("main.student_records"))

    if request.method == "POST":
        conducted = int(request.form.get("internal_exams_conducted", student.internal_exams_conducted or 3))
        attended = int(request.form.get("internal_exams_attended", student.internal_exams_attended or 3))
        if attended > conducted:
            flash(
                f"Invalid input: Exams student attended ({attended}) cannot exceed internal exams conducted ({conducted}).",
                "danger",
            )
            return redirect(url_for("main.student_profile", student_id=student_id))

        student.tuition_fees_up_to_date = int(request.form.get("tuition_fees_up_to_date", student.tuition_fees_up_to_date))
        student.debtor = int(request.form.get("debtor", student.debtor))
        student.scholarship_holder = int(request.form.get("scholarship_holder", student.scholarship_holder))
        student.has_semester_data = True
        student.internal_exams_conducted = conducted
        student.internal_exams_attended = attended
        student.internal_marks_pct = float(request.form.get("internal_marks_pct", student.internal_marks_pct or 70.0))
        student.attendance_pct = float(request.form.get("attendance_pct", student.attendance_pct or 80.0))
        student.sem_exam_score = float(request.form.get("sem_exam_score", student.sem_exam_score or 7.0))
        student.sem_exam_scale = request.form.get("sem_exam_scale", student.sem_exam_scale or "cgpa")

        record_audit_log(current_user.user_id, f"Updated academic/financial record for '{student_id}'.")
        db.session.commit()
        flash("Student academic & financial details updated.", "success")
        return redirect(url_for("main.student_profile", student_id=student_id))

    predictions = student.predictions.all()
    latest_pred = predictions[0] if predictions else None
    shap_items = latest_pred.shap_explanations.all() if latest_pred else []
    interventions = student.interventions.all()

    return render_template(
        "student_profile.html",
        student=student,
        predictions=predictions,
        latest_pred=latest_pred,
        shap_items=shap_items,
        interventions=interventions,
        prev_quals=PREVIOUS_QUALIFICATIONS_INDIAN,
    )


@main_bp.route("/model-performance")
@login_required
def model_performance():
    metrics = ModelMetric.query.order_by(ModelMetric.prediction_stage.asc(), ModelMetric.macro_f1.desc()).all()
    comp_path = os.path.join(BASE_DIR, "saved_models", "model_comparison_report.json")
    comp_report = {}
    if os.path.exists(comp_path):
        with open(comp_path, "r", encoding="utf-8") as f:
            comp_report = json.load(f)
    return render_template("model_performance.html", metrics=metrics, comp_report=comp_report)


@main_bp.route("/fairness-analysis")
@login_required
def fairness_analysis():
    fair_path = os.path.join(BASE_DIR, "saved_models", "fairness_report.json")
    fairness_data = {}
    if os.path.exists(fair_path):
        with open(fair_path, "r", encoding="utf-8") as f:
            fairness_data = json.load(f)
    return render_template("fairness_analysis.html", fairness=fairness_data)


@main_bp.route("/reports")
@login_required
def reports_analytics():
    students = Student.query.order_by(Student.student_id.asc()).all()

    eda_summary = {}
    eda_path = os.path.join(BASE_DIR, "data", "processed", "eda_summary.json")
    if os.path.exists(eda_path):
        with open(eda_path, "r", encoding="utf-8") as f:
            eda_summary = json.load(f)

    indian_val = {}
    val_path = os.path.join(BASE_DIR, "data", "processed", "indian_validation_summary.json")
    if os.path.exists(val_path):
        with open(val_path, "r", encoding="utf-8") as f:
            indian_val = json.load(f)

    context_records = []
    ctx_path = os.path.join(BASE_DIR, "data", "context", "india_context_reference.csv")
    if os.path.exists(ctx_path):
        context_records = pd.read_csv(ctx_path).to_dict(orient="records")

    return render_template(
        "reports_analytics.html",
        students=students,
        eda_summary=eda_summary,
        indian_val=indian_val,
        context_records=context_records,
    )


@main_bp.route("/reports/export-csv")
@login_required
def export_csv_report():
    students = Student.query.order_by(Student.student_id.asc()).all()
    csv_content = generate_predictions_csv(students)
    record_audit_log(current_user.user_id, "Exported full student predictions CSV report.")
    db.session.commit()
    return Response(
        csv_content,
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=student_dropout_risk_report.csv"},
    )


@main_bp.route("/reports/student-pdf/<student_id>")
@login_required
def export_student_pdf(student_id):
    student = db.session.get(Student, student_id)
    if not student or not student.latest_prediction:
        flash("No prediction available to generate PDF report for this student.", "warning")
        return redirect(url_for("main.student_records"))

    pred = student.latest_prediction
    shap_items = pred.shap_explanations.all()
    interventions = student.interventions.all()
    pdf_buffer = generate_student_pdf_report(student, pred, shap_items, interventions)

    record_audit_log(current_user.user_id, f"Downloaded PDF risk report for '{student_id}'.")
    db.session.commit()
    return send_file(
        pdf_buffer,
        as_attachment=True,
        download_name=f"{student_id}_Dropout_Risk_Report.pdf",
        mimetype="application/pdf",
    )
