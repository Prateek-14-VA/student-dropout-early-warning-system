import csv
import io
from datetime import datetime
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def generate_student_pdf_report(student, prediction, shap_items, interventions) -> io.BytesIO:
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=0.6 * inch,
        leftMargin=0.6 * inch,
        topMargin=0.6 * inch,
        bottomMargin=0.6 * inch,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Heading1"],
        fontSize=16,
        textColor=colors.HexColor("#0d3b66"),
        spaceAfter=6,
    )
    subtitle_style = ParagraphStyle(
        "ReportSub",
        parent=styles["Normal"],
        fontSize=9.5,
        textColor=colors.HexColor("#555555"),
        spaceAfter=14,
    )
    section_style = ParagraphStyle(
        "SectionHeader",
        parent=styles["Heading2"],
        fontSize=12,
        textColor=colors.HexColor("#1d3557"),
        spaceBefore=12,
        spaceAfter=6,
    )

    elements = []
    elements.append(Paragraph("Student Dropout Early Warning System (Explainable AI)", title_style))
    elements.append(
        Paragraph(
            f"Confidential Individual Risk & Intervention Report | Generated: {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}",
            subtitle_style,
        )
    )

    rank_str = f" (Rank: {student.entrance_rank})" if student.entrance_rank else ""
    elements.append(Paragraph("1. Student & Prediction Summary", section_style))
    summary_data = [
        ["Student ID & Name", f"{student.student_id} ({student.student_name or 'N/A'})", "Programme / Year", f"{student.program_name} ({student.academic_year})"],
        ["Specialization", student.specialization, "Admission Mode", f"{student.admission_mode_indian}{rank_str}"],
        ["Prediction Stage", prediction.prediction_stage.title(), "Model Used", prediction.model_name],
        ["Predicted Outcome", prediction.predicted_status, "Risk Category", prediction.risk_category],
        ["Dropout Probability", f"{prediction.dropout_probability * 100:.2f}%", "Enrolled / Graduate", f"{prediction.enrolled_probability * 100:.1f}% / {prediction.graduate_probability * 100:.1f}%"],
    ]
    t_summary = Table(summary_data, colWidths=[1.6 * inch, 1.8 * inch, 1.6 * inch, 2.0 * inch])
    t_summary.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f0f4f8")),
                ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#f0f4f8")),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    elements.append(t_summary)
    elements.append(Spacer(1, 10))

    elements.append(Paragraph("2. Explainable AI (SHAP) Top Contributing Factors", section_style))
    shap_rows = [["Factor", "Observed Value", "SHAP Impact", "Plain-English Explanation"]]
    for item in shap_items:
        shap_rows.append(
            [
                Paragraph(item.display_name, styles["Normal"]),
                Paragraph(str(item.readable_value), styles["Normal"]),
                f"{item.shap_value:+.4f} ({item.contribution_direction})",
                Paragraph(item.explanation_text, styles["Normal"]),
            ]
        )
    if len(shap_rows) == 1:
        shap_rows.append(["No SHAP records available", "-", "-", "-"])

    t_shap = Table(shap_rows, colWidths=[1.7 * inch, 1.1 * inch, 1.3 * inch, 2.9 * inch])
    t_shap.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1d3557")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    elements.append(t_shap)
    elements.append(Spacer(1, 10))

    elements.append(Paragraph("3. Recommended Mentor Interventions & Status", section_style))
    int_rows = [["Identified Risk Factor", "Recommended Action", "Priority", "Status"]]
    for iv in interventions:
        int_rows.append(
            [
                Paragraph(iv.risk_factor, styles["Normal"]),
                Paragraph(iv.recommended_action, styles["Normal"]),
                iv.priority,
                iv.intervention_status,
            ]
        )
    if len(int_rows) == 1:
        int_rows.append(["None recorded", "-", "-", "-"])

    t_int = Table(int_rows, colWidths=[1.8 * inch, 3.3 * inch, 0.8 * inch, 1.1 * inch])
    t_int.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f5132")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    elements.append(t_int)

    doc.build(elements)
    buffer.seek(0)
    return buffer


def generate_predictions_csv(students) -> str:
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(
        [
            "Student_ID", "Student_Name",
            "Program",
            "Specialization",
            "Academic_Year",
            "Admission_Mode",
            "Entrance_Rank",
            "Prev_Qual_Score",
            "Attendance_Pct",
            "Internal_Marks_Pct",
            "Latest_Stage",
            "Predicted_Status",
            "Dropout_Risk_Pct",
            "Risk_Category",
        ]
    )
    for stu in students:
        pred = stu.latest_prediction
        writer.writerow(
            [
                stu.student_id,
                stu.student_name or "Not Provided",
                stu.program_name,
                stu.specialization,
                stu.academic_year,
                stu.admission_mode_indian,
                stu.entrance_rank or "-",
                f"{stu.prev_qual_score} ({stu.prev_qual_scale})",
                f"{stu.attendance_pct}%" if stu.has_semester_data else "-",
                f"{stu.internal_marks_pct}%" if stu.has_semester_data else "-",
                pred.prediction_stage if pred else "Not Predicted",
                pred.predicted_status if pred else "-",
                round(pred.dropout_probability * 100, 2) if pred else "-",
                pred.risk_category if pred else "-",
            ]
        )
    return output.getvalue()

