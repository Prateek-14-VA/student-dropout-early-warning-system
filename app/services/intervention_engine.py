def recommend_interventions(
    student_data: dict,
    prediction_result: dict,
    shap_explanation: dict,
) -> list:
    """
    Rule-based Intervention Recommendation Engine tailored to Indian Higher Education.
    Evaluates fee arrears, scholarship status, admission readiness, attendance %,
    internal exam attendance/marks, and semester exam performance.
    """
    recommendations = []
    risk_category = prediction_result.get("risk_category", "Low Risk")
    stage = prediction_result.get("stage", "admission")

    tuition_paid = int(round(float(student_data.get("Tuition fees up to date", 1))))
    is_debtor = int(round(float(student_data.get("Debtor", 0))))
    has_scholarship = int(round(float(student_data.get("Scholarship holder", 0))))
    adm_grade = float(student_data.get("Admission grade", 120))

    # 1. Financial & Fee Arrears Rules
    if tuition_paid == 0 or is_debtor == 1:
        recommendations.append(
            {
                "risk_factor": "Tuition Fee Arrears / Debtor Status",
                "recommended_action": (
                    "Refer to Accounts & Financial Aid Office for flexible fee installment plan, "
                    "emergency fee waiver review, and NSP / State e-Pass scholarship guidance."
                ),
                "priority": "High",
            }
        )
    elif has_scholarship == 0 and risk_category in ("Medium Risk", "High Risk"):
        recommendations.append(
            {
                "risk_factor": "Unfunded Tuition / No Scholarship Support",
                "recommended_action": (
                    "Provide scholarship eligibility screening (NSP / Karnataka SSP / institutional merit-cum-means aid)."
                ),
                "priority": "Medium",
            }
        )

    # 2. Admission-Stage Academic Readiness Rules
    if adm_grade < 110.0:
        recommendations.append(
            {
                "risk_factor": "Low Qualifying / Entrance Score",
                "recommended_action": (
                    "Enroll in foundation bridge workshops and assign a peer-tutoring study group during Week 1."
                ),
                "priority": "Medium",
            }
        )

    # 3. Semester-1 Indian Academic Rules (Attendance %, Internals, Sem Exam)
    if stage == "semester":
        att_pct = float(student_data.get("_attendance_pct", 80.0))
        int_pct = float(student_data.get("_internal_marks_pct", 70.0))
        conducted = int(student_data.get("_internal_conducted", 3))
        attended = int(student_data.get("_internal_attended", 3))
        sem_pct = float(student_data.get("_sem_exam_pct", 65.0))

        if att_pct < 75.0:
            recommendations.append(
                {
                    "risk_factor": f"Attendance Shortage ({att_pct:.1f}% < 75% University Threshold)",
                    "recommended_action": (
                        "Trigger mandatory attendance monitoring, parent-mentor notification, and weekly class check-ins."
                    ),
                    "priority": "High",
                }
            )

        if conducted > 0 and attended < conducted:
            missed = conducted - attended
            recommendations.append(
                {
                    "risk_factor": f"Missed Internal Assessments ({missed} of {conducted} exams missed)",
                    "recommended_action": (
                        "Schedule mentor counselling to review absenteeism causes and arrange make-up internal test."
                    ),
                    "priority": "High",
                }
            )

        if int_pct < 50.0 or sem_pct < 50.0:
            recommendations.append(
                {
                    "risk_factor": f"Low Academic Performance (Internals: {int_pct:.1f}%, Sem Exam: {sem_pct:.1f}%)",
                    "recommended_action": (
                        "Assign subject faculty mentor for remedial classes, internal assessment coaching, and backlog prevention."
                    ),
                    "priority": "High",
                }
            )

    # 4. Compounding Risk Factor Escalation
    if len(recommendations) >= 2 or risk_category == "High Risk":
        recommendations.append(
            {
                "risk_factor": "Multiple Compounding Risk Indicators",
                "recommended_action": (
                    "Schedule 1-on-1 Personal & Career Counselling session with Senior Faculty Mentor and HoD review."
                ),
                "priority": "High",
            }
        )

    # 5. Default Preventive Check-in
    if not recommendations:
        recommendations.append(
            {
                "risk_factor": "No Critical Risk Factors Detected",
                "recommended_action": (
                    "Continue standard semester academic advising and encourage technical/skill-club participation."
                ),
                "priority": "Low",
            }
        )

    return recommendations
