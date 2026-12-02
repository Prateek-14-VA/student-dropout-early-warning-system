from datetime import datetime
from flask import Blueprint, flash, redirect, render_template, request, url_for
from flask_login import current_user, login_required
from app.models.db_models import Intervention, db, record_audit_log

intervention_bp = Blueprint("interventions", __name__, url_prefix="/interventions")


@intervention_bp.route("/")
@login_required
def list_interventions():
    status_filter = request.args.get("status", "").strip()
    priority_filter = request.args.get("priority", "").strip()

    query = Intervention.query
    if status_filter:
        query = query.filter(Intervention.intervention_status == status_filter)
    if priority_filter:
        query = query.filter(Intervention.priority == priority_filter)

    items = query.order_by(Intervention.intervention_id.desc()).all()
    return render_template(
        "interventions.html",
        interventions=items,
        status_filter=status_filter,
        priority_filter=priority_filter,
    )


@intervention_bp.route("/update/<int:intervention_id>", methods=["POST"])
@login_required
def update_intervention(intervention_id):
    iv = db.session.get(Intervention, intervention_id)
    if not iv:
        flash("Intervention record not found.", "danger")
        return redirect(url_for("interventions.list_interventions"))

    iv.intervention_status = request.form.get("intervention_status", iv.intervention_status)
    iv.assigned_mentor = request.form.get("assigned_mentor", iv.assigned_mentor).strip() or current_user.full_name
    iv.mentor_remarks = request.form.get("mentor_remarks", "").strip()

    follow_up_str = request.form.get("follow_up_date", "").strip()
    if follow_up_str:
        try:
            iv.follow_up_date = datetime.strptime(follow_up_str, "%Y-%m-%d").date()
        except ValueError:
            pass

    record_audit_log(
        current_user.user_id,
        f"Updated intervention #{intervention_id} ({iv.student_id}) to '{iv.intervention_status}'.",
    )
    db.session.commit()
    flash(f"Intervention for {iv.student_id} updated to '{iv.intervention_status}'.", "success")

    next_url = request.form.get("next") or url_for("interventions.list_interventions")
    return redirect(next_url)
