from functools import wraps
from flask import Blueprint, flash, redirect, render_template, request, url_for
from flask_login import current_user, login_required, login_user, logout_user
from app.models.db_models import AuditLog, User, db, record_audit_log

auth_bp = Blueprint("auth", __name__)


def role_required(*allowed_roles):
    """Decorator enforcing Role-Based Access Control (Admin, HoD, Mentor)."""
    def decorator(fn):
        @wraps(fn)
        @login_required
        def wrapper(*args, **kwargs):
            if current_user.role not in allowed_roles:
                flash(
                    f"Access denied: Your role ({current_user.role}) does not have permission for this page.",
                    "danger",
                )
                return redirect(url_for("main.dashboard"))
            return fn(*args, **kwargs)
        return wrapper
    return decorator


@auth_bp.route("/login", methods=["GET", "POST"])
def login():
    if current_user.is_authenticated:
        return redirect(url_for("main.dashboard"))

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        user = User.query.filter_by(username=username).first()
        if user and user.check_password(password):
            login_user(user)
            record_audit_log(user.user_id, f"User '{user.username}' ({user.role}) logged in.")
            db.session.commit()
            flash(f"Welcome back, {user.full_name}!", "success")
            next_page = request.args.get("next")
            return redirect(next_page or url_for("main.dashboard"))

        flash("Invalid username or password. Please try again.", "danger")

    return render_template("login.html")


@auth_bp.route("/logout")
@login_required
def logout():
    record_audit_log(current_user.user_id, f"User '{current_user.username}' logged out.")
    db.session.commit()
    logout_user()
    flash("You have been securely logged out.", "info")
    return redirect(url_for("auth.login"))


@auth_bp.route("/users", methods=["GET", "POST"])
@role_required("Admin")
def user_management():
    if request.method == "POST":
        action_type = request.form.get("action_type", "create")

        if action_type == "create":
            username = request.form.get("username", "").strip()
            full_name = request.form.get("full_name", "").strip()
            password = request.form.get("password", "").strip()
            role = request.form.get("role", "Mentor").strip()
            department = request.form.get("department", "MCA").strip()

            if not username or not full_name or len(password) < 6:
                flash("Username, full name, and a password (min 6 chars) are required.", "danger")
            elif role not in ("Admin", "HoD", "Mentor"):
                flash("Invalid role selected.", "danger")
            elif User.query.filter_by(username=username).first():
                flash(f"Username '{username}' already exists.", "warning")
            else:
                new_user = User(
                    username=username,
                    full_name=full_name,
                    role=role,
                    department=department,
                )
                new_user.set_password(password)
                db.session.add(new_user)
                record_audit_log(current_user.user_id, f"Created user '{username}' with role '{role}'.")
                db.session.commit()
                flash(f"Account '{username}' ({role}) created successfully.", "success")

        elif action_type == "delete":
            target_id = int(request.form.get("user_id", 0))
            if target_id == current_user.user_id:
                flash("You cannot delete your own active Admin account.", "warning")
            else:
                target_user = db.session.get(User, target_id)
                if target_user:
                    uname = target_user.username
                    db.session.delete(target_user)
                    record_audit_log(current_user.user_id, f"Deleted user account '{uname}'.")
                    db.session.commit()
                    flash(f"User '{uname}' removed.", "info")

        return redirect(url_for("auth.user_management"))

    users = User.query.order_by(User.user_id.asc()).all()
    logs = AuditLog.query.order_by(AuditLog.timestamp.desc()).limit(20).all()
    return render_template("user_management.html", users=users, logs=logs)
