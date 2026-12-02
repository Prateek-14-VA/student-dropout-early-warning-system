import os
from app import create_app
from app.models.db_models import db, User
from init_db import sync_model_metrics, seed_default_users, seed_sample_students

app = create_app(os.environ.get("FLASK_ENV", "production"))

with app.app_context():
    db.create_all()
    sync_model_metrics()
    seed_default_users()
    if User.query.count() > 0:
        seed_sample_students()
