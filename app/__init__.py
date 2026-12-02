import os
from flask import Flask
from flask_login import LoginManager
from flask_wtf.csrf import CSRFProtect

from config import config_by_name
from app.models.db_models import db, User
from ml_pipeline.feature_mappings import CATEGORY_LABELS

login_manager = LoginManager()
login_manager.login_view = "auth.login"
login_manager.login_message = "Please log in to access the Student Dropout Early Warning System."
login_manager.login_message_category = "warning"

csrf = CSRFProtect()


@login_manager.user_loader
def load_user(user_id):
    return db.session.get(User, int(user_id))


def create_app(config_name=None):
    if config_name is None:
        config_name = os.environ.get("FLASK_ENV", "development")

    app = Flask(__name__, instance_relative_config=False)
    app.config.from_object(config_by_name.get(config_name, config_by_name["development"]))

    db.init_app(app)
    login_manager.init_app(app)
    csrf.init_app(app)

    # Template helper to decode UCI numeric codes into readable text
    @app.template_filter("decode_uci")
    def decode_uci_filter(value, field_name):
        if field_name in CATEGORY_LABELS:
            try:
                return CATEGORY_LABELS[field_name].get(int(value), str(value))
            except Exception:
                return str(value)
        return str(value)

    # Register blueprints
    from app.routes.auth_routes import auth_bp
    from app.routes.main_routes import main_bp
    from app.routes.prediction_routes import prediction_bp
    from app.routes.intervention_routes import intervention_bp

    app.register_blueprint(auth_bp)
    app.register_blueprint(main_bp)
    app.register_blueprint(prediction_bp)
    app.register_blueprint(intervention_bp)

    return app
