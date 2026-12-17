"""Tests for the PyTorch part (Person 1). Uses a small synthetic frame, no database."""
import numpy as np
import pandas as pd
import pytest

from src.dl.data import make_dl_data
from src.dl.model import FireMLP
from src.dl.predictor import (TorchFirePredictor, load_numpy_predictor, load_predictor,
                              save_predictor)
from src.dl.trainer import DEFAULT_PARAMS, evaluate, train_model
from src.ml.data import FEATURES_CAT, FEATURES_NUM


def _frame(n=400, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "latitude": rng.uniform(-40, -12, n), "longitude": rng.uniform(115, 150, n),
        "scan": rng.uniform(0.3, 0.8, n), "track": rng.uniform(0.3, 0.8, n),
        "month": 10, "hour": rng.integers(0, 24, n),
        "daynight": rng.choice(["D", "N"], n),
        "confidence_class": rng.choice(["low", "nominal", "high"], n),
    })
    df["frp"] = np.exp(rng.normal(1.5, 1.0, n)) + (df["latitude"] < -25) * 5
    return df


@pytest.fixture(scope="module")
def data():
    return make_dl_data(_frame())


def test_shapes_and_types(data):
    assert data.X_train.dtype == np.float32
    assert data.X_train.shape[1] == data.X_val.shape[1] == data.X_test.shape[1] == data.n_features
    assert len(data.X_train) + len(data.X_val) + len(data.X_test) == 400
    assert len(data.X_test) == 80  # 20% test, same split as Project 2
    assert not np.isnan(data.X_train).any()
    assert set(np.unique(data.y_train)) <= {0.0, 1.0}


def test_preprocessor_fitted_on_training_rows_only(data):
    scaler = data.preprocessor.named_transformers_["num"].named_steps["sc"]
    assert scaler.n_samples_seen_ == len(data.X_train)


def test_model_output_shape():
    import torch
    out = FireMLP(11, [16, 8], 0.1)(torch.zeros(5, 11))
    assert out.shape == (5,)


def test_training_runs_and_is_reproducible(data):
    r1 = train_model(data, DEFAULT_PARAMS, epochs=4, patience=3, seed=1)
    r2 = train_model(data, DEFAULT_PARAMS, epochs=4, patience=3, seed=1)
    assert 1 <= len(r1.history) <= 4
    assert 0.0 <= r1.best_val_f1 <= 1.0
    assert r1.best_val_f1 == r2.best_val_f1
    m = evaluate(r1.model, data.X_test, data.y_test)
    assert 0.0 <= m["roc_auc"] <= 1.0 and len(m["confusion_matrix"]) == 2


def test_predictor_roundtrip_and_numpy_matches_torch(data, tmp_path):
    result = train_model(data, DEFAULT_PARAMS, epochs=3, patience=3, seed=1)
    pred = TorchFirePredictor(data.preprocessor, result.model)
    frame = _frame(10, seed=5)[FEATURES_NUM + FEATURES_CAT]
    p = pred.predict_proba(frame)
    assert p.shape == (10, 2) and np.allclose(p.sum(axis=1), 1.0)
    save_predictor(pred, tmp_path)
    assert np.allclose(load_predictor(tmp_path).predict_proba(frame), p, atol=1e-5)
    assert np.allclose(load_numpy_predictor(tmp_path).predict_proba(frame), p, atol=1e-4)


def test_unseen_category_does_not_crash(data):
    result = train_model(data, DEFAULT_PARAMS, epochs=2, patience=2, seed=1)
    pred = TorchFirePredictor(data.preprocessor, result.model)
    row = _frame(1)[FEATURES_NUM + FEATURES_CAT].copy()
    row["daynight"] = "X"
    assert pred.predict_proba(row).shape == (1, 2)