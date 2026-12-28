import streamlit as st
import pandas as pd
import joblib

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"


@st.cache_resource
def load_model(model_name):

    filename = (
        model_name.lower().replace(" ", "_")
        + "_pipeline.joblib"
    )

    model_path = MODEL_DIR / filename

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}"
        )

    return joblib.load(model_path)


def get_available_models():

    if not MODEL_DIR.exists():
        return []

    model_files = MODEL_DIR.glob(
        "*_pipeline.joblib"
    )

    model_names = [
        file.name
        .replace("_pipeline.joblib", "")
        .replace("_", " ")
        .title()
        for file in model_files
    ]

    return sorted(model_names)


@st.cache_data
def get_model_performance():

    path = MODEL_DIR / "model_performance_summary.csv"

    if path.exists():
        return pd.read_csv(path)

    return None


def predict_loan_default(model, input_data):

    df = pd.DataFrame([input_data])

    prediction = int(model.predict(df)[0])

    probabilities = model.predict_proba(df)[0]

    class_index = list(model.classes_).index(1)

    default_probability = float(
        probabilities[class_index]
    )

    return {
        "prediction": prediction,

        "prediction_label": (
            "Default" if prediction == 1
            else "No Default"
        ),

        "probability_default":
            default_probability,

        "probability_no_default":
            1 - default_probability,

        "confidence":
            float(max(probabilities))
    }


def get_risk_level(score):

    if score < 0.30:
        return "Low"

    elif score < 0.60:
        return "Moderate"

    return "High"


def get_recommendations(risk_level):

    recommendations = {

        "Low": [
            "Continue routine account monitoring.",
            "Encourage timely repayment.",
            "Review financial information periodically."
        ],

        "Moderate": [
            "Review repayment affordability.",
            "Verify income and existing obligations.",
            "Consider proactive repayment reminders."
        ],

        "High": [
            "Refer the case for manual review.",
            "Verify applicant financial information.",
            "Assess suitable repayment assistance.",
            "Consider a structured repayment plan."
        ]
    }

    return recommendations[risk_level]