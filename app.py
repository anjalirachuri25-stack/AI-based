import csv
import io
import os
from datetime import datetime, timedelta

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, redirect, render_template, request, send_file, session, url_for
from flask_login import LoginManager, UserMixin, current_user, login_required, login_user, logout_user
from flask_sqlalchemy import SQLAlchemy
from sqlalchemy import or_
from werkzeug.security import check_password_hash, generate_password_hash


BASE_DIR = os.path.abspath(os.path.dirname(__file__))
app = Flask(__name__)
app.config["SECRET_KEY"] = os.getenv("SECRET_KEY", "development-change-this-secret")
app.config["SQLALCHEMY_DATABASE_URI"] = os.getenv(
    "DATABASE_URL", f"sqlite:///{os.path.join(BASE_DIR, 'fraud_detection.db')}"
)
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

db = SQLAlchemy(app)
login_manager = LoginManager(app)
login_manager.login_view = "login"


class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(120), nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False, index=True)
    password_hash = db.Column(db.String(255), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)


class Transaction(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    transaction_id = db.Column(db.String(64), unique=True, nullable=False, index=True)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False)
    amount = db.Column(db.Float, nullable=False)
    transaction_type = db.Column(db.String(50), nullable=False)
    location = db.Column(db.String(120), nullable=False)
    transaction_time = db.Column(db.DateTime, nullable=False)
    account_identifier = db.Column(db.String(120), nullable=False)
    device_info = db.Column(db.String(120), nullable=False)
    prediction = db.Column(db.String(20), nullable=False)
    risk_score = db.Column(db.Float, nullable=False)
    explanation = db.Column(db.Text, nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    user = db.relationship("User", backref="transactions")


class FraudPrediction(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    transaction_db_id = db.Column(db.Integer, db.ForeignKey("transaction.id"), nullable=False)
    probability = db.Column(db.Float, nullable=False)
    model_name = db.Column(db.String(120), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)


class FraudAlert(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    transaction_db_id = db.Column(db.Integer, db.ForeignKey("transaction.id"), nullable=False)
    severity = db.Column(db.String(20), nullable=False)
    message = db.Column(db.Text, nullable=False)
    status = db.Column(db.String(20), default="Open")
    created_at = db.Column(db.DateTime, default=datetime.utcnow)


@login_manager.user_loader
def load_user(user_id):
    return db.session.get(User, int(user_id))


MODEL_PATH = os.path.join(BASE_DIR, "models", "fraud_model.joblib")
MODEL_META_PATH = os.path.join(BASE_DIR, "models", "model_metadata.joblib")


def load_model():
    if not os.path.exists(MODEL_PATH):
        return None, None
    return joblib.load(MODEL_PATH), joblib.load(MODEL_META_PATH)


def transaction_features(amount, transaction_time):
    _, metadata = load_model()
    if not metadata:
        return None
    elapsed_seconds = (
        transaction_time.hour * 3600
        + transaction_time.minute * 60
        + transaction_time.second
    )
    amount_scaled = float(np.log1p(max(amount, 0)))
    features = [elapsed_seconds]
    medians = metadata["median_pca"]
    features.extend(medians)
    features.append(amount_scaled)
    return pd.DataFrame([features], columns=metadata["feature_columns"])


@app.route("/")
def home():
    return render_template("home.html")


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        data = request.form
        name = data.get("name", "").strip()
        email = data.get("email", "").strip().lower()
        password = data.get("password", "")
        if not name or not email or len(password) < 8:
            return render_template("register.html", error="Enter a name, valid email, and password of at least 8 characters.")
        if User.query.filter_by(email=email).first():
            return render_template("register.html", error="An account with this email already exists.")
        user = User(name=name, email=email, password_hash=generate_password_hash(password))
        db.session.add(user)
        db.session.commit()
        login_user(user)
        return redirect(url_for("dashboard"))
    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        user = User.query.filter_by(email=email).first()
        if not user or not check_password_hash(user.password_hash, password):
            return render_template("login.html", error="Invalid email or password.")
        login_user(user)
        return redirect(url_for("dashboard"))
    return render_template("login.html")


@app.route("/logout")
@login_required
def logout():
    logout_user()
    return redirect(url_for("login"))


@app.route("/dashboard")
@login_required
def dashboard():
    transactions = Transaction.query.filter_by(user_id=current_user.id).order_by(Transaction.created_at.desc()).all()
    total = len(transactions)
    fraud = sum(1 for tx in transactions if tx.prediction == "Fraud")
    genuine = total - fraud
    fraud_percent = round((fraud / total * 100), 1) if total else 0
    recent = transactions[:8]
    labels = []
    genuine_counts = []
    fraud_counts = []
    for offset in range(6, -1, -1):
        day = datetime.utcnow().date() - timedelta(days=offset)
        labels.append(day.strftime("%a"))
        day_items = [tx for tx in transactions if tx.created_at.date() == day]
        genuine_counts.append(sum(tx.prediction == "Genuine" for tx in day_items))
        fraud_counts.append(sum(tx.prediction == "Fraud" for tx in day_items))
    model, _ = load_model()
    model_ready = model is not None
    return render_template(
        "dashboard.html",
        total=total,
        genuine=genuine,
        fraud=fraud,
        fraud_percent=fraud_percent,
        recent=recent,
        labels=labels,
        genuine_counts=genuine_counts,
        fraud_counts=fraud_counts,
        model_ready=model_ready,
    )


@app.route("/analyze", methods=["GET", "POST"])
@login_required
def analyze():
    if request.method == "POST":
        required = ["transaction_id", "amount", "transaction_type", "location",
                    "transaction_time", "account_identifier", "device_info"]
        missing = [field for field in required if not request.form.get(field, "").strip()]
        if missing:
            return jsonify({"error": "Please complete all required fields."}), 400
        try:
            amount = float(request.form["amount"])
            if amount <= 0:
                raise ValueError
            transaction_time = datetime.fromisoformat(request.form["transaction_time"])
        except (ValueError, TypeError):
            return jsonify({"error": "Enter a valid amount and transaction time."}), 400
        if Transaction.query.filter_by(transaction_id=request.form["transaction_id"].strip()).first():
            return jsonify({"error": "Transaction ID already exists."}), 409

        model, metadata = load_model()
        if model is None:
            return jsonify({"error": "The trained model is missing. Run train_model.py first."}), 503
        features = transaction_features(amount, transaction_time)
        probability = float(model.predict_proba(features)[0][1])
        threshold = metadata["threshold"]
        prediction = "Fraud" if probability >= threshold else "Genuine"
        risk_score = round(probability * 100, 1)

        indicators = []
        if amount >= metadata["high_amount_threshold"]:
            indicators.append("transaction amount is unusually high")
        if transaction_time.hour in (0, 1, 2, 3, 4, 5):
            indicators.append("transaction occurred during a high-risk night window")
        if request.form["transaction_type"].lower() in ("online", "international", "withdrawal"):
            indicators.append("transaction type has elevated monitoring risk")
        if not indicators:
            indicators.append("no strong rule-based anomaly indicators")
        explanation = "; ".join(indicators).capitalize() + "."

        tx = Transaction(
            transaction_id=request.form["transaction_id"].strip(),
            user_id=current_user.id,
            amount=amount,
            transaction_type=request.form["transaction_type"].strip(),
            location=request.form["location"].strip(),
            transaction_time=transaction_time,
            account_identifier=request.form["account_identifier"].strip(),
            device_info=request.form["device_info"].strip(),
            prediction=prediction,
            risk_score=risk_score,
            explanation=explanation,
        )
        db.session.add(tx)
        db.session.flush()
        db.session.add(FraudPrediction(
            transaction_db_id=tx.id,
            probability=risk_score,
            model_name="RandomForestClassifier",
        ))
        if prediction == "Fraud":
            db.session.add(FraudAlert(
                transaction_db_id=tx.id,
                severity="High" if risk_score >= 75 else "Medium",
                message="Suspicious transaction detected. Verify the account and payment authorization before processing.",
            ))
        db.session.commit()
        return jsonify({
            "transaction_id": tx.transaction_id,
            "prediction": prediction,
            "risk_score": risk_score,
            "explanation": explanation,
            "transaction_db_id": tx.id,
        })
    return render_template("analyze.html")


@app.route("/result/<int:transaction_db_id>")
@login_required
def result(transaction_db_id):
    tx = db.session.get(Transaction, transaction_db_id)
    if not tx or tx.user_id != current_user.id:
        return redirect(url_for("history"))
    return render_template("result.html", tx=tx)


@app.route("/history")
@login_required
def history():
    query = Transaction.query.filter_by(user_id=current_user.id)
    search = request.args.get("search", "").strip()
    prediction = request.args.get("prediction", "")
    if search:
        like = f"%{search}%"
        query = query.filter(or_(Transaction.transaction_id.ilike(like),
                                 Transaction.location.ilike(like),
                                 Transaction.account_identifier.ilike(like)))
    if prediction in ("Fraud", "Genuine"):
        query = query.filter_by(prediction=prediction)
    transactions = query.order_by(Transaction.created_at.desc()).all()
    return render_template("history.html", transactions=transactions)


@app.route("/alerts")
@login_required
def alerts():
    alerts = (db.session.query(FraudAlert)
              .join(Transaction, FraudAlert.transaction_db_id == Transaction.id)
              .filter(Transaction.user_id == current_user.id)
              .order_by(FraudAlert.created_at.desc()).all())
    return render_template("alerts.html", alerts=alerts)


@app.route("/reports")
@login_required
def reports():
    transactions = Transaction.query.filter_by(user_id=current_user.id).all()
    labels = []
    counts = []
    fraud_counts = []
    for offset in range(29, -1, -1):
        day = datetime.utcnow().date() - timedelta(days=offset)
        labels.append(day.strftime("%b %d"))
        day_items = [tx for tx in transactions if tx.created_at.date() == day]
        counts.append(len(day_items))
        fraud_counts.append(sum(tx.prediction == "Fraud" for tx in day_items))
    return render_template("reports.html", labels=labels, counts=counts, fraud_counts=fraud_counts)


@app.route("/reports/export")
@login_required
def export_report():
    transactions = Transaction.query.filter_by(user_id=current_user.id).order_by(Transaction.created_at.desc()).all()
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["Transaction ID", "Amount", "Type", "Location", "Time", "Prediction", "Risk Score", "Explanation"])
    for tx in transactions:
        writer.writerow([tx.transaction_id, tx.amount, tx.transaction_type, tx.location,
                         tx.transaction_time.isoformat(), tx.prediction, tx.risk_score, tx.explanation])
    response = send_file(
        io.BytesIO(output.getvalue().encode("utf-8")),
        mimetype="text/csv",
        as_attachment=True,
        download_name="fraud_report.csv",
    )
    return response


@app.route("/about")
def about():
    _, metadata = load_model()
    metrics = metadata["metrics"] if metadata else None
    return render_template("about.html", metrics=metrics)


@app.route("/api/dashboard")
@login_required
def dashboard_api():
    transactions = Transaction.query.filter_by(user_id=current_user.id).all()
    fraud = sum(tx.prediction == "Fraud" for tx in transactions)
    return jsonify({
        "total": len(transactions),
        "genuine": len(transactions) - fraud,
        "fraud": fraud,
    })


with app.app_context():
    db.create_all()


if __name__ == "__main__":
    app.run(debug=True)
