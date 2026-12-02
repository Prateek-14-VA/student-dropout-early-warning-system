import io
import os
import sys
import pytest

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from app import create_app
from app.models.db_models import db, User, Student, Prediction, Intervention
from init_db import sync_model_metrics, seed_default_users


@pytest.fixture
def client(tmp_path):
    """Create an isolated test Flask app with an in-memory SQLite database."""
    os.environ["DATABASE_URL"] = f"sqlite:///{tmp_path / 'test_ews.db'}"
    app = create_app("development")
    app.config["TESTING"] = True
    app.config["WTF_CSRF_ENABLED"] = False  # Disable CSRF token check in unit test client

    with app.app_context():
        db.create_all()
        sync_model_metrics()
        seed_default_users()
        yield app.test_client()
        db.session.remove()
        db.drop_all()


def login(client, username, password):
    return client.post(
        "/login",
        data={"username": username, "password": password},
        follow_redirects=True,
    )


def test_login_and_logout(client):
    res = login(client, "admin", "Admin@123")
    assert res.status_code == 200
    assert b"Institutional Early Warning Dashboard" in res.data

    res_out = client.get("/logout", follow_redirects=True)
    assert b"Institutional Sign In" in res_out.data


def test_role_based_access_control(client):
    # Mentor should be blocked from Admin-only /users route
    login(client, "mentor_1", "Mentor@123")
    res = client.get("/users", follow_redirects=True)
    assert b"Access denied" in res.data


def test_student_registration_and_admission_prediction(client):
    login(client, "admin", "Admin@123")
    res = client.post(
        "/students/register",
        data={
            "student_id": "STU-TEST-001",
            "student_name": "Test Student One",
            "academic_year": "2026-27",
            "age_at_enrollment": "20",
            "gender": "1",
            "program_name": "BE",
            "be_branch": "CSE - Computer Science and Engineering",
            "specialization": "Distributed Systems",
            "marital_status": "1",
            "admission_mode_indian": "KEA",
            "entrance_rank": "3200",
            "previous_qualification": "1",
            "prev_qual_scale": "percentage",
            "prev_qual_score": "85.0",
            "tuition_fees_up_to_date": "1",
            "debtor": "0",
            "scholarship_holder": "1",
        },
        follow_redirects=True,
    )
    assert res.status_code == 200
    assert b"Dropout Risk Assessment Result" in res.data
    assert b"STU-TEST-001" in res.data


def test_invalid_internal_exams_validation(client):
    login(client, "admin", "Admin@123")
    res = client.post(
        "/students/register",
        data={
            "student_id": "STU-TEST-ERR",
            "student_name": "Invalid Exam Student",
            "program_name": "MCA",
            "specialization": "AI",
            "admission_mode_indian": "Management Quota",
            "prev_qual_scale": "cgpa",
            "prev_qual_score": "7.5",
            "include_semester": "1",
            "internal_exams_conducted": "3",
            "internal_exams_attended": "5",  # Invalid: attended > conducted
            "internal_marks_pct": "70",
            "attendance_pct": "80",
            "sem_exam_scale": "cgpa",
            "sem_exam_score": "7.5",
        },
        follow_redirects=True,
    )
    assert b"cannot exceed internal exams conducted" in res.data


def test_semester_prediction_shap_and_pdf_report(client):
    login(client, "admin", "Admin@123")
    # 1. Create admission prediction
    client.post(
        "/predict/admission",
        data={
            "student_id": "STU-TEST-002",
            "student_name": "At Risk Student",
            "program_name": "BCom",
            "specialization": "Finance",
            "admission_mode_indian": "Management Quota",
            "prev_qual_scale": "percentage",
            "prev_qual_score": "55.0",
            "tuition_fees_up_to_date": "0",
            "debtor": "1",
            "scholarship_holder": "0",
        },
        follow_redirects=True,
    )

    # 2. Run semester prediction
    res_sem = client.post(
        "/predict/semester",
        data={
            "student_id": "STU-TEST-002",
            "tuition_fees_up_to_date": "0",
            "debtor": "1",
            "internal_exams_conducted": "3",
            "internal_exams_attended": "1",
            "internal_marks_pct": "38.0",
            "attendance_pct": "58.0",
            "sem_exam_scale": "cgpa",
            "sem_exam_score": "4.8",
        },
        follow_redirects=True,
    )
    assert res_sem.status_code == 200
    assert b"High Risk" in res_sem.data

    # 3. Verify SHAP page loads
    with client.application.app_context():
        pred = Prediction.query.filter_by(student_id="STU-TEST-002", prediction_stage="semester").first()
        pred_id = pred.prediction_id

    res_shap = client.get(f"/predict/shap/{pred_id}")
    assert res_shap.status_code == 200
    assert b"Individual Prediction Explanation" in res_shap.data

    # 4. Verify PDF download
    res_pdf = client.get("/reports/student-pdf/STU-TEST-002")
    assert res_pdf.status_code == 200
    assert res_pdf.mimetype == "application/pdf"


def test_csv_batch_upload_and_intervention_update(client):
    login(client, "admin", "Admin@123")
    csv_content = (
        "student_id,student_name,program_name,be_branch,specialization,academic_year,"
        "age_at_enrollment,gender,admission_mode_indian,entrance_rank,prev_qual_score,"
        "prev_qual_scale,tuition_fees_up_to_date,debtor,scholarship_holder\n"
        "STU-CSV-01,Arjun Das,MCA,,Cloud Computing,2026-27,22,1,KEA,5100,72.0,percentage,1,0,0\n"
    )
    data = {
        "stage": "admission",
        "csv_file": (io.BytesIO(csv_content.encode("utf-8")), "batch.csv"),
    }
    res_csv = client.post("/predict/csv-upload", data=data, content_type="multipart/form-data", follow_redirects=True)
    assert res_csv.status_code == 200
    assert b"STU-CSV-01" in res_csv.data

    # Update an intervention
    with client.application.app_context():
        iv = Intervention.query.filter_by(student_id="STU-CSV-01").first()
        iv_id = iv.intervention_id

    res_iv = client.post(
        f"/interventions/update/{iv_id}",
        data={
            "assigned_mentor": "Prof. Mentor",
            "intervention_status": "Completed",
            "follow_up_date": "2026-12-15",
            "mentor_remarks": "Counselling session completed.",
        },
        follow_redirects=True,
    )
    assert res_iv.status_code == 200
    assert b"Completed" in res_iv.data
