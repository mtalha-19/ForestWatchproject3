
"""Model tab for ForestWatch dashboard: Random Forest and MLP."""

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from src.dl.predictor import load_numpy_predictor


BASE_DIR = Path(__file__).resolve().parents[2]

RF_MODEL_PATH = BASE_DIR / "models" / "best_model.joblib"
RF_METRICS_PATH = BASE_DIR / "models" / "metrics.json"

MLP_DIR = BASE_DIR / "models" / "dl"
MLP_CONFIG_PATH = MLP_DIR / "config.json"


@st.cache_resource
def load_rf_model():
    """Load the saved Random Forest pipeline."""
    return joblib.load(RF_MODEL_PATH)


@st.cache_data
def load_rf_metrics():
    """Load Random Forest evaluation metrics."""
    with open(RF_METRICS_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


@st.cache_resource
def load_mlp_model():
    """Load the saved MLP predictor using NumPy inference."""
    return load_numpy_predictor(folder=MLP_DIR)


@st.cache_data
def load_mlp_config():
    """Load MLP configuration and evaluation metrics."""
    with open(MLP_CONFIG_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


def render_model_tab():
    """Display model performance and allow fire-intensity predictions."""

    st.header("Fire Intensity Prediction")
    st.write(
        "Compare Random Forest and Multi-Layer Perceptron models "
        "for predicting high-intensity satellite fire detections."
    )

    model_choice = st.selectbox(
        "Select Prediction Model",
        ["Random Forest", "MLP (Deep Learning)"],
    )

    # Load the selected model and its evaluation metrics.
    try:
        if model_choice == "Random Forest":

            if not RF_MODEL_PATH.exists():
                st.error("Random Forest model file not found.")
                return

            if not RF_METRICS_PATH.exists():
                st.error("Random Forest metrics file not found.")
                return

            model = load_rf_model()
            metrics = load_rf_metrics()

            performance = {
                "Baseline F1": metrics["baseline_cv_f1"]["dummy"],
                "Best CV F1": metrics["best_cv_f1"],
                "Test F1": metrics["test_f1"],
                "Test ROC-AUC": metrics["test_roc_auc"],
            }

            matrix = metrics["confusion_matrix"]

        else:

            required_files = [
                MLP_CONFIG_PATH,
                MLP_DIR / "preprocessor.joblib",
                MLP_DIR / "weights.npz",
            ]

            if not all(path.exists() for path in required_files):
                st.error("One or more MLP model files are missing.")
                return

            model = load_mlp_model()
            config = load_mlp_config()
            metrics = config["test_metrics"]

            performance = {
                "Validation F1": config["val_metrics"]["f1"],
                "Test F1": metrics["f1"],
                "Test ROC-AUC": metrics["roc_auc"],
                "Test Recall": metrics["recall"],
            }

            matrix = metrics["confusion_matrix"]

    except Exception as exc:
        st.error(f"Could not load the selected model: {exc}")
        return

    # Model performance.
    st.subheader(f"{model_choice} Performance")

    columns = st.columns(4)

    for column, (label, value) in zip(columns, performance.items()):
        column.metric(label, f"{value:.4f}")

    # Confusion matrix.
    st.subheader("Confusion Matrix")

    matrix_df = pd.DataFrame(
        matrix,
        index=["Actual: Not High", "Actual: High"],
        columns=["Predicted: Not High", "Predicted: High"],
    )

    st.dataframe(matrix_df, use_container_width=True)

    # Prediction form.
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
                st.warning(
                    f"{model_choice} predicts HIGH intensity."
                )
            else:
                st.success(
                    f"{model_choice} predicts NOT HIGH intensity."
                )

        except Exception as exc:
            st.error(f"Prediction failed: {exc}")

    st.caption(
        "Limitation: This prediction estimates the intensity class "
        "of a satellite detection. It does not confirm an actual wildfire."
    )