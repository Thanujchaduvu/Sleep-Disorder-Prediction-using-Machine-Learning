# app.py
import os
import io
import json
import pickle
import uuid
import base64
from jinja2 import Undefined
import copy
import pandas as pd
import numpy as np
from flask import session, redirect, url_for, render_template
from datetime import datetime
import pandas as pd
import copy
from jinja2 import Undefined
from datetime import datetime
from flask import (
    Flask, render_template, request, redirect, url_for, session,
    flash, jsonify, send_file
)
from werkzeug.utils import secure_filename

# Matplotlib/Seaborn for EDA static images
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# -------------------------
# App setup
# -------------------------
app = Flask(__name__)
app.secret_key = "super_secret_key_change_me"

UPLOAD_FOLDER = "uploads"
STATIC_EDA_DIR = os.path.join("static", "eda")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(STATIC_EDA_DIR, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
ALLOWED_EXT = {"csv", "xlsx", "xls"}

# -------------------------
# Helpers to load pickles safely
# -------------------------
def _safe_load(path, default=None):
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except Exception:
        return default

# -------------------------
# Load models + assets (trained by train_models.py)
# -------------------------
MODEL_DIR = "models"
boost_model = _safe_load(os.path.join(MODEL_DIR, "sleep_boost.pkl"))
qda_model   = _safe_load(os.path.join(MODEL_DIR, "sleep_quadra.pkl"))
scaler      = _safe_load(os.path.join(MODEL_DIR, "scaler.pkl"))
feature_columns = _safe_load(os.path.join(MODEL_DIR, "feature_columns.pkl"), [])
label_encoder   = _safe_load(os.path.join(MODEL_DIR, "label_encoder.pkl"))
occ_encoder     = _safe_load(os.path.join(MODEL_DIR, "occupation_encoder.pkl"))
metrics         = _safe_load(os.path.join(MODEL_DIR, "metrics.pkl"), {})

# If feature_columns missing, set a safe default (won't break)
if not feature_columns:
    feature_columns = [
        "Gender","Age","Occupation","Sleep_Duration","Quality_Of_Sleep",
        "Physical_Activity_Level","Stress_Level","Bmi_Category",
        "Heart_Rate","Daily_Steps","Systolic","Diastolic"
    ]

CLASS_NAMES = ["Healthy", "Insomnia", "Sleep Apnea"]

# -------------------------
# Simple auth (pickle users)
# -------------------------
USERS_PICKLE = "users.pkl"

def _load_users():
    if not os.path.exists(USERS_PICKLE):
        return {}
    try:
        with open(USERS_PICKLE, "rb") as f:
            return pickle.load(f)
    except Exception:
        return {}

def _save_users(users: dict):
    with open(USERS_PICKLE, "wb") as f:
        pickle.dump(users, f)

# -------------------------
# Utilities
# -------------------------
def _allowed_file(fname: str):
    return "." in fname and fname.rsplit(".", 1)[1].lower() in ALLOWED_EXT

def _risk_tag(pred_label: str, prob_max: float) -> str:
    if pred_label == "Healthy":
        return "🟢 No Risk"
    if prob_max > 0.80:
        return "🔴 High Risk"
    if prob_max > 0.50:
        return "🟡 Moderate Risk"
    return "🔵 Low Risk"

def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # keep column names consistent with training (underscores + title case)
    df.columns = df.columns.str.strip().str.replace(" ", "_").str.title()
    return df

def _preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert incoming dataframe to the feature matrix expected by the model.
    This is defensive (works even if some columns missing).
    """
    df = _normalize_columns(df)

    # Gender
    if "Gender" in df.columns:
        df["Gender"] = df["Gender"].astype(str).map({"Male":1,"Female":0}).fillna(0)
    else:
        df["Gender"] = 0

    # Occupation -> encode if encoder exists
    if "Occupation" in df.columns and occ_encoder is not None:
        df["Occupation"] = df["Occupation"].astype(str).str.strip()
        allowed = set(occ_encoder.classes_.tolist())
        fallback = occ_encoder.classes_[0] if len(occ_encoder.classes_) else ""
        df["Occupation"] = df["Occupation"].apply(lambda x: x if x in allowed else fallback)
        try:
            df["Occupation"] = occ_encoder.transform(df["Occupation"])
        except Exception:
            df["Occupation"] = 0
    else:
        df["Occupation"] = 0

    # BMI category -> numeric mapping
    if "Bmi_Category" in df.columns:
        df["Bmi_Category"] = df["Bmi_Category"].astype(str).str.strip().replace("Normal Weight","Normal")
        df["Bmi_Category"] = df["Bmi_Category"].map({"Normal":0,"Overweight":1,"Obese":2}).fillna(0)
    else:
        df["Bmi_Category"] = 0

    # Blood pressure -> Systolic / Diastolic
    if "Blood_Pressure" in df.columns:
        bp = df["Blood_Pressure"].astype(str).str.extract(r"(\d+)\s*/\s*(\d+)")
        df["Systolic"] = pd.to_numeric(bp[0], errors="coerce").fillna(120)
        df["Diastolic"] = pd.to_numeric(bp[1], errors="coerce").fillna(80)
        df = df.drop(columns=["Blood_Pressure"], errors="ignore")
    else:
        if "Systolic" not in df.columns:
            df["Systolic"] = 120
        if "Diastolic" not in df.columns:
            df["Diastolic"] = 80

    # Ensure numeric values for known numeric fields (best-effort)
    numeric_cols = ["Age","Sleep_Duration","Quality_Of_Sleep","Physical_Activity_Level",
                    "Stress_Level","Heart_Rate","Daily_Steps","Systolic","Diastolic"]
    for c in numeric_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)

    # Ensure all feature_columns exist
    for col in feature_columns:
        if col not in df.columns:
            df[col] = 0

    X = df.reindex(columns=feature_columns, fill_value=0).astype(float)

    # Scale if scaler present
    if scaler is not None:
        try:
            X[X.columns] = scaler.transform(X[X.columns])
        except Exception:
            # fallback: leave unscaled
            pass

    return X

def _save_last_dataset(df: pd.DataFrame):
    """
    Persist last uploaded ORIGINAL dataset (with normalized columns) for EDA.
    """
    try:
        df_norm = _normalize_columns(df)
        df_norm.to_pickle(os.path.join(UPLOAD_FOLDER, "last_df.pkl"))
    except Exception:
        pass

def _load_last_dataset():
    p = os.path.join(UPLOAD_FOLDER, "last_df.pkl")
    if os.path.exists(p):
        try:
            return pd.read_pickle(p)
        except Exception:
            return None
    return None

def _tally(iterable):
    out = {}
    for x in iterable:
        out[x] = out.get(x, 0) + 1
    return out

def _to_base64_png(fig):
    """
    Helper to convert current matplotlib figure to base64 png string.
    """
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    buf.seek(0)
    encoded = base64.b64encode(buf.read()).decode("utf-8")
    plt.close(fig)
    return encoded

# -------------------------
# Routes: Home / Auth
# -------------------------
@app.route("/")
def home():
    return render_template("home.html", active_page="home")

@app.route("/login", methods=["GET","POST"])
def login():
    users = _load_users()
    if request.method == "POST":
        email = request.form.get("email","").strip()
        pw = request.form.get("password","").strip()
        if email in users and users[email]==pw:
            session["loggedin"] = True
            session["username"] = email
            flash("✅ Successfully logged in!","success")
            return redirect(url_for("home"))
        else:
            flash("❌ Invalid login credentials","error")
    return render_template("login.html", active_page="login")

@app.route("/signup", methods=["GET","POST"])
def signup():
    users = _load_users()
    if request.method == "POST":
        email = request.form.get("email","").strip()
        pw = request.form.get("password","").strip()
        if email in users:
            flash("⚠️ User already exists. Please login.","error")
        else:
            users[email] = pw
            _save_users(users)
            flash("✅ Registration successful. Please login.","success")
            return redirect(url_for("login"))
    return render_template("signup.html", active_page="signup")

@app.route("/logout")
def logout():
    session.clear()
    flash("✅ You have been logged out.","success")
    return redirect(url_for("home"))

# -------------------------
# Upload (Batch) → Predictions
# -------------------------
@app.route("/upload", methods=["GET","POST"])
def upload():
    if not session.get("loggedin"):
        return redirect(url_for("login"))

    preds = []
    if request.method == "POST":
        f = request.files.get("file")
        if not f or f.filename == "":
            flash("⚠️ No file selected","error")
            return redirect(url_for("upload"))

        fname = secure_filename(f.filename)
        path = os.path.join(app.config["UPLOAD_FOLDER"], fname)
        f.save(path)

        try:
            df_orig = pd.read_excel(path) if fname.lower().endswith(("xls","xlsx")) else pd.read_csv(path)
            _save_last_dataset(df_orig)
            X = _preprocess(df_orig.copy())

            if boost_model is None or qda_model is None or label_encoder is None:
                flash("❌ Models/encoders not loaded; cannot predict.","error")
                return render_template("upload.html", predictions=[], active_page="upload")

            gb_preds = boost_model.predict(X)
            qda_preds = qda_model.predict(X)
            gb_proba = boost_model.predict_proba(X)

            for i in range(len(df_orig)):
                gb_label = label_encoder.inverse_transform([gb_preds[i]])[0]
                qda_label = label_encoder.inverse_transform([qda_preds[i]])[0]
                conf = float(np.max(gb_proba[i]))
                risk = _risk_tag(gb_label, conf)
                preds.append({
                    "index": i+1,
                    "original_data": df_orig.iloc[i].to_dict(),
                    "boost": gb_label,
                    "quadra": qda_label,
                    "risk": risk
                })

            session["last_batch"] = preds
            flash(f"✅ Predicted {len(preds)} records.","success")
        except Exception as e:
            flash(f"❌ Error processing file: {e}","error")
        finally:
            try:
                os.remove(path)
            except Exception:
                pass

    return render_template("upload.html", predictions=preds, active_page="upload")

# -------------------------
# Single Patient Prediction
# -------------------------
@app.route("/prediction", methods=["GET","POST"])
def prediction():
    if not session.get("loggedin"):
        return redirect(url_for("login"))

    # Get occupations for dropdown
    occupations = []
    if occ_encoder is not None:
        try:
            occupations = list(occ_encoder.classes_)
        except Exception:
            occupations = []

    result = None

    if request.method == "POST":
        # Collect raw input from form
        raw = {k:v for k,v in request.form.items()}
        df = pd.DataFrame([raw])
        X = _preprocess(df)

        # Check if models are loaded
        if boost_model is None or label_encoder is None:
            flash("❌ Model not available for prediction.", "error")
            return render_template(
                "prediction.html", prediction_result=None,
                occupations=occupations, active_page="prediction"
            )

        # Predictions
        gb_pred = boost_model.predict(X)[0]
        qda_pred = qda_model.predict(X)[0] if qda_model else gb_pred  # fallback
        gb_proba = boost_model.predict_proba(X)[0]

        # Convert numeric labels to class names
        gb_label = label_encoder.inverse_transform([gb_pred])[0]
        qda_label = label_encoder.inverse_transform([qda_pred])[0]
        conf = float(np.max(gb_proba))

        # Compute risk tag
        risk = _risk_tag(gb_label, conf)

        # Suggestions based on patient data
        sleep_hours = float(raw.get("Sleep_Duration") or raw.get("Sleep Duration", 7))
        hr = float(raw.get("Heart_Rate") or raw.get("Heart Rate", 70))
        steps = int(raw.get("Daily_Steps") or raw.get("Daily Steps", 5000))
        stress = float(raw.get("Stress_Level") or raw.get("Stress Level", 5))

        suggestions = {
            "Sleep": "Aim for 7-9 hours of sleep." if sleep_hours < 7 else "Sleep duration looks OK.",
            "Heart Rate": "Maintain 60-100 bpm for adults." if (hr < 60 or hr > 100) else "Heart rate in normal range.",
            "Daily Steps": "Try to reach at least 7000 steps daily." if steps < 7000 else "Step count is good.",
            "Stress": "Try stress reduction techniques." if stress > 6 else "Stress level seems manageable."
        }

        # Return full result for template
        result = {
            "boost": gb_label,
            "quadra": qda_label,
            "risk": risk,
            "suggestions": suggestions
        }

    return render_template(
        "prediction.html",
        prediction_result=result,
        occupations=occupations,
        active_page="prediction"
    )

# -------------------------
# Performance Analysis (Bar + Pie + extras)
# -------------------------
@app.route("/performance_analysis")
def performance_analysis():
    if not session.get("loggedin"):
        return redirect(url_for("login"))

    # Prepare analysis_data dictionary
    analysis = {
        "distribution": {"Healthy": 10, "Insomnia": 5, "Sleep Apnea": 2},
        "gb_accuracy": 0.85,
        "qda_accuracy": 0.80,
        "gb_cm": None,
        "qda_cm": None,
        "roc_plots": [],
        "timestamp": datetime.utcnow().isoformat() + "Z"
    }

    # Prepare chart data for bar/pie charts
    chart_data = {
        "labels": list(analysis["distribution"].keys()),
        "counts": list(analysis["distribution"].values()),
        "total": sum(analysis["distribution"].values())
    }

    # Most frequent disorder
    disorder_result = max(analysis["distribution"], key=analysis["distribution"].get)

    return render_template(
        "performance_analysis.html",
        metrics=analysis,           # pass metrics explicitly
        chart_data=chart_data,      # for JS charts
        disorder_result=disorder_result,
        active_page="analysis"
    )
#----------
# EDA Route (Static Images)
@app.route("/eda")
def eda():
    if not session.get("loggedin"):
        return redirect(url_for("login"))

    df = _load_last_dataset()
    if df is None or df.empty:
        flash("⚠️ Upload a dataset first to view EDA.", "warning")
        return redirect(url_for("upload"))

    df = _normalize_columns(df)

    num_cols = ["Age", "Sleep_Duration", "Quality_Of_Sleep", "Physical_Activity_Level",
                "Stress_Level", "Heart_Rate", "Daily_Steps"]
    cat_col = "Occupation"
    target_col = "Sleep_Disorder" if "Sleep_Disorder" in df.columns else None

    for c in num_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    num_df = df[[c for c in num_cols if c in df.columns]].dropna(how="all")
    sns.set_theme(style="whitegrid")

    run_id = uuid.uuid4().hex
    out = {}

    def savefig(name):
        path = os.path.join(STATIC_EDA_DIR, f"{name}_{run_id}.png")
        plt.savefig(path, bbox_inches="tight", dpi=140)
        plt.close()
        out[name] = "/" + path.replace("\\", "/")
        return path

    # Histogram (Sleep_Duration)
    if "Sleep_Duration" in num_df.columns:
        fig = plt.figure(figsize=(6,4))
        sns.histplot(num_df["Sleep_Duration"].dropna(), kde=False)
        plt.title("Histogram: Sleep Duration")
        savefig("hist_sleep_duration")

    # KDE
    if "Quality_Of_Sleep" in num_df.columns:
        fig = plt.figure(figsize=(6,4))
        if target_col and target_col in df.columns:
            for cls in CLASS_NAMES:
                subset = df[df[target_col]==cls]["Quality_Of_Sleep"].astype(float)
                if not subset.empty:
                    sns.kdeplot(subset.dropna(), label=cls, fill=True, common_norm=False, alpha=.3)
            plt.legend()
        else:
            sns.kdeplot(num_df["Quality_Of_Sleep"].dropna(), fill=True)
        plt.title("KDE: Quality Of Sleep")
        savefig("kde_quality")

    # Count plot (Occupation)
    if cat_col in df.columns:
        fig = plt.figure(figsize=(7,4))
        sns.countplot(data=df, x=cat_col)
        plt.xticks(rotation=30, ha="right")
        plt.title("Count by Occupation")
        savefig("count_occupation")

    # Scatter: Stress vs Sleep_Duration
    if "Stress_Level" in num_df.columns and "Sleep_Duration" in num_df.columns:
        fig = plt.figure(figsize=(6,4))
        if target_col and target_col in df.columns:
            sns.scatterplot(data=df, x="Stress_Level", y="Sleep_Duration", hue=target_col, alpha=0.7)
        else:
            sns.scatterplot(data=df, x="Stress_Level", y="Sleep_Duration", alpha=0.7)
        plt.title("Scatter: Stress vs Sleep Duration")
        savefig("scatter_stress_sleep")

    # Line: Daily Steps over Age (binned mean)
    if "Age" in num_df.columns and "Daily_Steps" in num_df.columns:
        fig = plt.figure(figsize=(6,4))
        tmp = df[["Age","Daily_Steps"]].dropna()
        if not tmp.empty:
            tmp["AgeBin"] = pd.to_numeric(tmp["Age"], errors="coerce").fillna(0).astype(int)
            g = tmp.groupby("AgeBin")["Daily_Steps"].mean().reset_index()
            sns.lineplot(data=g, x="AgeBin", y="Daily_Steps")
            plt.title("Line: Avg Daily Steps vs Age")
            savefig("line_steps_age")

    # Box: Quality_Of_Sleep by Sleep_Disorder
    if "Quality_Of_Sleep" in num_df.columns:
        fig = plt.figure(figsize=(6,4))
        if target_col and target_col in df.columns:
            sns.boxplot(data=df, x=target_col, y="Quality_Of_Sleep")
        else:
            sns.boxplot(y=num_df["Quality_Of_Sleep"])
        plt.title("Box: Quality Of Sleep")
        savefig("box_quality")

    # Heatmap: correlations
    if not num_df.empty and num_df.shape[1] >= 2:
        fig = plt.figure(figsize=(6,5))
        corr = num_df.corr(numeric_only=True)
        sns.heatmap(corr, annot=False, cmap="coolwarm", square=True)
        plt.title("Heatmap: Feature Correlations")
        savefig("heatmap_corr")

    return render_template("eda.html", images=out, active_page="eda")

# -------------------------
# API route for analysis data (optional)
# -------------------------
@app.route("/get_analysis_data")
def get_analysis_data():
    if not session.get("loggedin"):
        return jsonify({"error": "Unauthorized"}), 403

    last_preds = session.get("last_batch", [])
    dist = {}
    if last_preds:
        for p in last_preds:
            dist[p["boost"]] = dist.get(p["boost"], 0) + 1
    else:
        dist = metrics.get("overall_sleep_disorder_distribution", {}) or {}

    return jsonify({
        "distribution": dist,
        "metrics": metrics or {}
    })



# -------------------------
# Run
# -------------------------
if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)