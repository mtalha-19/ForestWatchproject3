
import json
from pathlib import Path

import joblib
import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "best_model.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"


def test_model_loads():
    if not MODEL_PATH.exists():
        pytest.skip("Saved model is not available.")

    model = joblib.load(MODEL_PATH)
    assert model is not None


def test_model_predict_proba():
    if not MODEL_PATH.exists():
        pytest.skip("Saved model is not available.")

    model = joblib.load(MODEL_PATH)

    sample = pd.DataFrame([{
        "latitude": -25.0,
        "longitude": 134.0,
        "scan": 0.4,
        "track": 0.4,
        "month": 1,
        "hour": 3,
        "daynight": "D",
        "confidence_class": "nominal",
    }])

    probability = model.predict_proba(sample)[0][1]

    assert 0.0 <= probability <= 1.0


def test_metrics_contain_test_f1():
    if not METRICS_PATH.exists():
        pytest.skip("Metrics file is not available.")

    with open(METRICS_PATH, "r", encoding="utf-8") as file:
        metrics = json.load(file)

    assert "test_f1" in metrics
