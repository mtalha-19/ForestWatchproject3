
"""Model tab for ForestWatch dashboard."""

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


BASE_DIR = Path(__file__).resolve().parents[2]
MODEL_PATH = BASE_DIR / "models" / "best_model.joblib"
METRICS_PATH = BASE_DIR / "models" / "metrics.json"


@st.cache_resource
def load_model():
    """Load the saved machine-learning pipeline once."""
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metrics():
    """Load saved model evaluation metrics."""
    with open(METRICS_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


def render_model_tab():
    """Display model performance and allow fire-intensity predictions."""

    st.header("Fire Intensity Prediction")
    st.write(
        "Use the saved machine-learning model to estimate whether "
        "a satellite fire detection belongs to the high-intensity class."
    )

    if not MODEL_PATH.exists():
        st.error("Model file not found: models/best_model.joblib")
        return

    if not METRICS_PATH.exists():
        st.error("Model metrics file not found: models/metrics.json")
        return

    try:
        model = load_model()
        metrics = load_metrics()
    except Exception as exc:
        st.error(f"Could not load the model or its metrics: {exc}")
        return

    st.subheader("Model Performance")

    baseline = metrics["baseline_cv_f1"]["dummy"]
    best_cv = metrics["best_cv_f1"]
    test_f1 = metrics["test_f1"]
    roc_auc = metrics["test_roc_auc"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Baseline F1", f"{baseline:.4f}")
    c2.metric("Best CV F1", f"{best_cv:.4f}")
    c3.metric("Test F1", f"{test_f1:.4f}")
    c4.metric("Test ROC-AUC", f"{roc_auc:.4f}")

    st.subheader("Confusion Matrix")

    matrix = metrics["confusion_matrix"]
    matrix_df = pd.DataFrame(
        matrix,
        index=["Actual: Not High", "Actual: High"],
        columns=["Predicted: Not High", "Predicted: High"],
    )
    st.dataframe(matrix_df, use_container_width=True)

    st.divider()
    st.subheader("Try a Prediction")
    st.write("Enter the details of a satellite fire detection.")

    with st.form("fire_prediction_form"):
        col1, col2 = st.columns(2)

        with col1:
            latitude = st.number_input(
                "Latitude",
                min_value=-44.0,
                max_value=-10.0,
                value=-25.0,
                step=0.01,
            )
            longitude = st.number_input(
                "Longitude",
                min_value=112.0,
                max_value=154.0,
                value=134.0,
                step=0.01,
            )
            scan = st.number_input(
                "Scan",
                min_value=0.0,
                max_value=5.0,
                value=0.4,
                step=0.01,
            )
            track = st.number_input(
                "Track",
                min_value=0.0,
                max_value=5.0,
                value=0.4,
                step=0.01,
            )

        with col2:
            month = st.selectbox("Month", list(range(1, 13)), index=0)
            hour = st.selectbox("Hour (UTC)", list(range(24)), index=12)
            daynight = st.selectbox("Day/Night", ["D", "N"])
            confidence_class = st.selectbox(
                "Confidence Class",
                ["low", "nominal", "high"],
            )

        submitted = st.form_submit_button(
            "Predict Fire Intensity",
            use_container_width=True,
        )

    if submitted:
        input_data = pd.DataFrame(
            [{
                "latitude": latitude,
                "longitude": longitude,
                "scan": scan,
                "track": track,
                "month": month,
                "hour": hour,
                "daynight": daynight,
                "confidence_class": confidence_class,
            }]
        )

        try:
            probability = float(model.predict_proba(input_data)[0][1])
            prediction = int(model.predict(input_data)[0])

            st.subheader("Prediction Result")
            st.metric(
                "High-Intensity Probability",
                f"{probability * 100:.2f}%",
            )

            if prediction == 1:
                st.warning("The model predicts HIGH intensity.")
            else:
                st.success("The model predicts NOT HIGH intensity.")

        except Exception as exc:
            st.error(f"Prediction failed: {exc}")

    st.caption(
        "Limitation: This prediction estimates the intensity class of a "
        "satellite detection. It does not confirm an actual wildfire."
    )
