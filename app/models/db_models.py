from datetime import datetime, date
from flask_login import UserMixin
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import check_password_hash, generate_password_hash

from ml_pipeline.indian_schema_adapter import (
    INDIAN_ADMISSION_MODES,
    INDIAN_PROGRAMS,
    compute_admission_grade_uci,
    normalize_score_to_pct,
    pct_to_uci_20,
    pct_to_uci_200,
)

db = SQLAlchemy()


class User(UserMixin, db.Model):
    """System users with Role-Based Access Control (Admin, HoD, Mentor)."""
    __tablename__ = "users"

    user_id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    username = db.Column(db.String(64), unique=True, nullable=False, index=True)
    full_name = db.Column(db.String(120), nullable=False)
    password_hash = db.Column(db.String(256), nullable=False)
    role = db.Column(db.String(20), nullable=False, default="Mentor")
    department = db.Column(db.String(100), nullable=True, default="MCA")
    created_at = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)

    audit_logs = db.relationship("AuditLog", backref="user", lazy="dynamic", cascade="all, delete-orphan")

    def get_id(self):
        return str(self.user_id)

    def set_password(self, raw_password: str):
        self.password_hash = generate_password_hash(raw_password)

    def check_password(self, raw_password: str) -> bool:
        return check_password_hash(self.password_hash, raw_password)


class Student(db.Model):
    """
    Indian Higher Education student profile mapped cleanly to UCI #697 ML features.
    student_name is used strictly for mentor identification and is never passed to ML models.
    """
    __tablename__ = "students"

    student_id = db.Column(db.String(32), primary_key=True)
    student_name = db.Column(db.String(120), nullable=True, default="Not Provided")
    academic_year = db.Column(db.String(16), nullable=False, default="2026-27")

    program_name = db.Column(db.String(32), nullable=False, default="MCA")
    be_branch = db.Column(db.String(120), nullable=True)
    specialization = db.Column(db.String(120), nullable=False, default="General / Core MCA")

    age_at_enrollment = db.Column(db.Integer, nullable=False, default=21)
    gender = db.Column(db.Integer, nullable=False, default=1)
    marital_status = db.Column(db.Integer, nullable=False, default=1)
    admission_mode_indian = db.Column(db.String(40), nullable=False, default="KEA")
    entrance_rank = db.Column(db.Integer, nullable=True)

    previous_qualification = db.Column(db.Integer, nullable=False, default=40)
    prev_qual_score = db.Column(db.Float, nullable=False, default=75.0)
    prev_qual_scale = db.Column(db.String(16), nullable=False, default="percentage")

    tuition_fees_up_to_date = db.Column(db.Integer, nullable=False, default=1)
    debtor = db.Column(db.Integer, nullable=False, default=0)
    scholarship_holder = db.Column(db.Integer, nullable=False, default=0)
    international = db.Column(db.Integer, nullable=False, default=0)

    has_semester_data = db.Column(db.Boolean, nullable=False, default=False)
    internal_exams_conducted = db.Column(db.Integer, nullable=True, default=3)
    internal_exams_attended = db.Column(db.Integer, nullable=True, default=3)
    internal_marks_pct = db.Column(db.Float, nullable=True, default=72.0)
    attendance_pct = db.Column(db.Float, nullable=True, default=82.0)
    sem_exam_score = db.Column(db.Float, nullable=True, default=7.2)
    sem_exam_scale = db.Column(db.String(16), nullable=True, default="cgpa")

    sem1_enrolled = db.Column(db.Integer, nullable=True, default=6)
    sem1_approved = db.Column(db.Integer, nullable=True, default=6)

    created_at = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)

    predictions = db.relationship(
        "Prediction",
        backref="student",
        lazy="dynamic",
        cascade="all, delete-orphan",
        order_by="desc(Prediction.prediction_date)",
    )
    interventions = db.relationship(
        "Intervention",
        backref="student",
        lazy="dynamic",
        cascade="all, delete-orphan",
        order_by="desc(Intervention.intervention_id)",
    )

    @property
    def prev_qual_pct(self) -> float:
        return normalize_score_to_pct(self.prev_qual_score, self.prev_qual_scale)

    @property
    def sem_exam_pct(self) -> float:
        return normalize_score_to_pct(self.sem_exam_score or 0.0, self.sem_exam_scale or "cgpa")

    def to_feature_dict(self) -> dict:
        prog_info = INDIAN_PROGRAMS.get(self.program_name, INDIAN_PROGRAMS["MCA"])
        mode_info = INDIAN_ADMISSION_MODES.get(self.admission_mode_indian, INDIAN_ADMISSION_MODES["KEA"])

        prev_pct = self.prev_qual_pct
        prev_grade_200 = pct_to_uci_200(prev_pct)
        adm_grade_200 = compute_admission_grade_uci(
            prev_pct, self.admission_mode_indian, self.entrance_rank
        )

        enrolled = int(self.sem1_enrolled or 6)
        conducted = int(self.internal_exams_conducted or 3)
        attended = min(conducted, int(self.internal_exams_attended or 0))
        unattempted = max(0, conducted - attended)

        sem_pct = self.sem_exam_pct
        att_pct = float(self.attendance_pct if self.attendance_pct is not None else 80.0)
        int_pct = float(self.internal_marks_pct if self.internal_marks_pct is not None else 70.0)

        composite_sem_pct = (0.70 * sem_pct) + (0.30 * int_pct)
        if att_pct < 65.0:
            composite_sem_pct *= 0.85

        sem1_grade_20 = pct_to_uci_20(composite_sem_pct)

        if composite_sem_pct < 40.0 or attended == 0:
            approved = 0
        else:
            pass_fraction = min(1.0, max(0.0, (composite_sem_pct - 30.0) / 55.0))
            if conducted > 0:
                pass_fraction *= (attended / conducted)
            approved = int(round(enrolled * pass_fraction))

        return {
            "Marital status": self.marital_status,
            "Application mode": mode_info["uci_app_mode"],
            "Application order": 1,
            "Course": prog_info["uci_course_code"],
            "Daytime/evening attendance": 1,
            "Previous qualification": self.previous_qualification,
            "Previous qualification (grade)": prev_grade_200,
            "Nacionality": 1,
            "Mother's qualification": 1,
            "Father's qualification": 1,
            "Mother's occupation": 5,
            "Father's occupation": 5,
            "Admission grade": adm_grade_200,
            "Displaced": 0,
            "Educational special needs": 0,
            "Debtor": self.debtor,
            "Tuition fees up to date": self.tuition_fees_up_to_date,
            "Gender": self.gender,
            "Scholarship holder": self.scholarship_holder,
            "Age at enrollment": self.age_at_enrollment,
            "International": self.international,
            "Curricular units 1st sem (credited)": 0,
            "Curricular units 1st sem (enrolled)": enrolled,
            "Curricular units 1st sem (evaluations)": max(approved, int(round(enrolled * (attended / conducted))) if conducted > 0 else enrolled),
            "Curricular units 1st sem (approved)": approved,
            "Curricular units 1st sem (grade)": sem1_grade_20,
            "Curricular units 1st sem (without evaluations)": unattempted,
            "Unemployment rate": 10.8,
            "Inflation rate": 1.4,
            "GDP": 1.74,
            "_attendance_pct": att_pct,
            "_internal_marks_pct": int_pct,
            "_internal_conducted": conducted,
            "_internal_attended": attended,
            "_sem_exam_pct": sem_pct,
        }

    @property
    def latest_prediction(self):
        return self.predictions.first()


class Prediction(db.Model):
    __tablename__ = "predictions"

    prediction_id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    student_id = db.Column(db.String(32), db.ForeignKey("students.student_id"), nullable=False, index=True)
    prediction_stage = db.Column(db.String(20), nullable=False)
    predicted_status = db.Column(db.String(20), nullable=False)
    dropout_probability = db.Column(db.Float, nullable=False)
    enrolled_probability = db.Column(db.Float, nullable=False)
    graduate_probability = db.Column(db.Float, nullable=False)
    risk_category = db.Column(db.String(20), nullable=False)
    model_name = db.Column(db.String(64), nullable=False)
    prediction_date = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)

    shap_explanations = db.relationship(
        "ShapExplanation", backref="prediction", lazy="dynamic", cascade="all, delete-orphan"
    )
    interventions = db.relationship(
        "Intervention", backref="prediction", lazy="dynamic", cascade="all, delete-orphan"
    )


class ShapExplanation(db.Model):
    __tablename__ = "shap_explanations"

    explanation_id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    prediction_id = db.Column(db.Integer, db.ForeignKey("predictions.prediction_id"), nullable=False, index=True)
    feature_name = db.Column(db.String(80), nullable=False)
    display_name = db.Column(db.String(120), nullable=False)
    feature_value = db.Column(db.String(64), nullable=False)
    readable_value = db.Column(db.String(120), nullable=False)
    shap_value = db.Column(db.Float, nullable=False)
    contribution_direction = db.Column(db.String(32), nullable=False)
    explanation_text = db.Column(db.Text, nullable=False)


class Intervention(db.Model):
    __tablename__ = "interventions"

    intervention_id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    student_id = db.Column(db.String(32), db.ForeignKey("students.student_id"), nullable=False, index=True)
    prediction_id = db.Column(db.Integer, db.ForeignKey("predictions.prediction_id"), nullable=False, index=True)
    risk_factor = db.Column(db.String(160), nullable=False)
    recommended_action = db.Column(db.Text, nullable=False)
    priority = db.Column(db.String(20), nullable=False, default="Medium")
    assigned_mentor = db.Column(db.String(100), nullable=False, default="Prof. Mentor")
    intervention_status = db.Column(db.String(32), nullable=False, default="Pending")
    follow_up_date = db.Column(db.Date, nullable=True, default=date.today)
    mentor_remarks = db.Column(db.Text, nullable=True, default="")
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)


class ModelMetric(db.Model):
    __tablename__ = "model_metrics"

    metric_id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    model_name = db.Column(db.String(64), nullable=False)
    prediction_stage = db.Column(db.String(20), nullable=False)
    accuracy = db.Column(db.Float, nullable=False)
    macro_f1 = db.Column(db.Float, nullable=False)
    dropout_recall = db.Column(db.Float, nullable=False)
    roc_auc = db.Column(db.Float, nullable=False)
    is_selected = db.Column(db.Boolean, nullable=False, default=False)
    evaluation_date = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)


class AuditLog(db.Model):
    __tablename__ = "audit_logs"

    log_id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.user_id"), nullable=True)
    action = db.Column(db.String(255), nullable=False)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)


def record_audit_log(user_id, action: str):
    entry = AuditLog(user_id=user_id, action=action)
    db.session.add(entry)

