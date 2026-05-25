import os
import pickle
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, auc
)

MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

GENDER_MAP = {"Male": 1, "Female": 0}
BMI_MAP = {"Normal": 0, "Overweight": 1, "Obese": 2, "Normal Weight": 0}
ALLOWED_CLASSES = ["Healthy", "Insomnia", "Sleep Apnea"]

def train_and_save_models(file_path="sleep_health_and_lifestyle_dataset.csv"):
    df = pd.read_csv(file_path) if file_path.lower().endswith(".csv") else pd.read_excel(file_path)
    df.columns = df.columns.str.strip().str.replace(" ", "_").str.title()

    # Drop ID if present
    if "Person_Id" in df.columns:
        df.drop("Person_Id", axis=1, inplace=True)

    # Gender
    df["Gender"] = df.get("Gender", "Female").astype(str).map(GENDER_MAP).fillna(0)

    # Occupation encoder
    occ_le = LabelEncoder()
    if "Occupation" in df.columns:
        df["Occupation"] = df["Occupation"].astype(str).str.strip()
        occ_le.fit(df["Occupation"].unique())
        df["Occupation"] = occ_le.transform(df["Occupation"])
    else:
        df["Occupation"] = 0

    # BMI category
    df["Bmi_Category"] = (
        df.get("Bmi_Category", "Normal")
        .astype(str).str.strip().replace("Normal Weight", "Normal")
        .map(BMI_MAP).fillna(0)
    )

    # Target
    if "Sleep_Disorder" not in df.columns:
        raise ValueError("Dataset must include 'Sleep_Disorder' column.")
    df["Sleep_Disorder"] = df["Sleep_Disorder"].astype(str).str.strip()

    # Enforce only the 3 classes
    df = df[df["Sleep_Disorder"].isin(ALLOWED_CLASSES)].copy()
    target_le = LabelEncoder()
    target_le.fit(ALLOWED_CLASSES)
    df["Sleep_Disorder"] = target_le.transform(df["Sleep_Disorder"])

    # Blood pressure
    if "Blood_Pressure" in df.columns:
        bp = df["Blood_Pressure"].astype(str).str.extract(r"(\d+)\s*/\s*(\d+)")
        df["Systolic"] = pd.to_numeric(bp[0], errors="coerce").fillna(120)
        df["Diastolic"] = pd.to_numeric(bp[1], errors="coerce").fillna(80)
        df.drop("Blood_Pressure", axis=1, inplace=True)
    else:
        df["Systolic"], df["Diastolic"] = 120, 80

    features = [
        "Gender","Age","Occupation","Sleep_Duration","Quality_Of_Sleep",
        "Physical_Activity_Level","Stress_Level","Bmi_Category","Heart_Rate",
        "Daily_Steps","Systolic","Diastolic"
    ]
    for col in features:
        df[col] = pd.to_numeric(df.get(col, 0), errors="coerce").fillna(0)

    X = df[features]
    y = df["Sleep_Disorder"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )

    gb = GradientBoostingClassifier(random_state=42).fit(X_train, y_train)
    qda = QuadraticDiscriminantAnalysis().fit(X_train, y_train)

    # Save artifacts
    pickle.dump(gb, open(os.path.join(MODEL_DIR, "sleep_boost.pkl"), "wb"))
    pickle.dump(qda, open(os.path.join(MODEL_DIR, "sleep_quadra.pkl"), "wb"))
    pickle.dump(scaler, open(os.path.join(MODEL_DIR, "scaler.pkl"), "wb"))
    pickle.dump(features, open(os.path.join(MODEL_DIR, "feature_columns.pkl"), "wb"))
    pickle.dump(target_le, open(os.path.join(MODEL_DIR, "label_encoder.pkl"), "wb"))
    pickle.dump(occ_le, open(os.path.join(MODEL_DIR, "occupation_encoder.pkl"), "wb"))

    # Metrics
    gb_pred = gb.predict(X_test)
    qda_pred = qda.predict(X_test)
    metrics = {
        "gb_acc": float(accuracy_score(y_test, gb_pred)),
        "qda_acc": float(accuracy_score(y_test, qda_pred)),
        "gb_precision": float(precision_score(y_test, gb_pred, average="weighted", zero_division=0)),
        "qda_precision": float(precision_score(y_test, qda_pred, average="weighted", zero_division=0)),
        "gb_recall": float(recall_score(y_test, gb_pred, average="weighted", zero_division=0)),
        "qda_recall": float(recall_score(y_test, qda_pred, average="weighted", zero_division=0)),
        "gb_f1": float(f1_score(y_test, gb_pred, average="weighted", zero_division=0)),
        "qda_f1": float(f1_score(y_test, qda_pred, average="weighted", zero_division=0)),
        "gb_cm": confusion_matrix(y_test, gb_pred).tolist(),
        "qda_cm": confusion_matrix(y_test, qda_pred).tolist(),
    }

    # Helpful distributions (overall, occupation, stress)
    # For overall true labels
    inv = target_le.inverse_transform(y).tolist()
    overall = pd.Series(inv).value_counts().to_dict()
    metrics["overall_sleep_disorder_distribution"] = overall

    if "Occupation" in df.columns:
        occ_inv = pd.Series(occ_le.inverse_transform(df["Occupation"])).value_counts().to_dict()
        metrics["occupation_distribution"] = occ_inv

    if "Stress_Level" in df.columns:
        metrics["stress_level_distribution"] = df["Stress_Level"].value_counts().to_dict()

    # Save
    pickle.dump(metrics, open(os.path.join(MODEL_DIR, "metrics.pkl"), "wb"))
    print("✅ Trained & saved models + metrics to 'models/'")

if __name__ == "__main__":
    train_and_save_models("sleep_health_and_lifestyle_dataset.csv")
