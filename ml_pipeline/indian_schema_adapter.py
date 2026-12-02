"""
Indian Higher Education Schema & Feature Normalization Adapter.
Maps Indian academic fields (BE + 17 branches, MCA, MBA, BCom, MCom, BBA, BCA, BA, BSc,
manual specialization, KEA/Management Quota, CGPA/Percentage, Attendance %, Internal Marks)
cleanly to UCI #697 ML model inputs.
"""

BE_BRANCHES = [
    "CSE - Computer Science and Engineering",
    "ISE - Information Science and Engineering",
    "ECE - Electronics and Communication Engineering",
    "EEE - Electrical and Electronics Engineering",
    "ME - Mechanical Engineering",
    "CE - Civil Engineering",
    "AI & ML - Artificial Intelligence and Machine Learning",
    "AI & DS - Artificial Intelligence and Data Science",
    "CSE (Cyber Security) - Computer Science – Cyber Security",
    "CSE (IoT) - Computer Science – Internet of Things",
    "CSE (IoT & Cyber Security) - IoT and Cyber Security",
    "Robotics - Robotics and Automation",
    "BT - Biotechnology",
    "Chemical - Chemical Engineering",
    "Aerospace - Aerospace Engineering",
    "Automobile - Automobile Engineering",
]

INDIAN_PROGRAMS = {
    "BE": {
        "label": "B.E. (Bachelor of Engineering)",
        "uci_course_code": 9119,
        "has_branch": True,
    },
    "MCA": {
        "label": "MCA (Master of Computer Applications)",
        "uci_course_code": 9119,
        "has_branch": False,
    },
    "MBA": {
        "label": "MBA (Master of Business Administration)",
        "uci_course_code": 9147,
        "has_branch": False,
    },
    "BCom": {
        "label": "B.Com (Bachelor of Commerce)",
        "uci_course_code": 9147,
        "has_branch": False,
    },
    "MCom": {
        "label": "M.Com (Master of Commerce)",
        "uci_course_code": 9147,
        "has_branch": False,
    },
    "BBA": {
        "label": "BBA (Bachelor of Business Administration)",
        "uci_course_code": 9670,
        "has_branch": False,
    },
    "BCA": {
        "label": "BCA (Bachelor of Computer Applications)",
        "uci_course_code": 9119,
        "has_branch": False,
    },
    "BA": {
        "label": "B.A. (Bachelor of Arts)",
        "uci_course_code": 9773,
        "has_branch": False,
    },
    "BSc": {
        "label": "B.Sc. (Bachelor of Science)",
        "uci_course_code": 9003,
        "has_branch": False,
    },
}

INDIAN_ADMISSION_MODES = {
    "KEA": {
        "label": "KEA (KCET / PGCET State Counselling)",
        "uci_app_mode": 1,
        "requires_rank": True,
    },
    "Other Govt Exams": {
        "label": "Other Govt Exams (COMEDK / JEE / MAT / GATE)",
        "uci_app_mode": 17,
        "requires_rank": True,
    },
    "Management Quota": {
        "label": "Management Quota (Direct Institutional Admission)",
        "uci_app_mode": 7,
        "requires_rank": False,
    },
}

PREVIOUS_QUALIFICATIONS_INDIAN = {
    1: "12th / PUC (Pre-University)",
    40: "Bachelor's Degree (BCA / BSc / BCom / BBA / BA / BE)",
    39: "Diploma / Polytechnic",
    43: "Postgraduate Degree",
}


def normalize_score_to_pct(score: float, scale_type: str) -> float:
    val = float(score or 0.0)
    if scale_type == "cgpa":
        val = max(0.0, min(10.0, val))
        return round(val * 10.0, 2)
    return round(max(0.0, min(100.0, val)), 2)


def pct_to_uci_200(pct: float) -> float:
    return round((max(0.0, min(100.0, pct)) / 100.0) * 200.0, 2)


def pct_to_uci_20(pct: float) -> float:
    return round((max(0.0, min(100.0, pct)) / 100.0) * 20.0, 2)


def compute_admission_grade_uci(
    prev_qual_pct: float, admission_mode: str, entrance_rank: int | None
) -> float:
    base_200 = pct_to_uci_200(prev_qual_pct)
    if admission_mode in ("KEA", "Other Govt Exams") and entrance_rank and entrance_rank > 0:
        if entrance_rank <= 5000:
            rank_score_200 = 175.0
        elif entrance_rank <= 15000:
            rank_score_200 = 155.0
        elif entrance_rank <= 40000:
            rank_score_200 = 135.0
        elif entrance_rank <= 80000:
            rank_score_200 = 118.0
        else:
            rank_score_200 = 102.0
        return round(0.55 * base_200 + 0.45 * rank_score_200, 2)
    return base_200
