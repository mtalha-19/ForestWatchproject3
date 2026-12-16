import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.ml.pipeline import build_pipeline


def _make_sample_df(n: int = 20) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    df = pd.DataFrame(
        {
            "latitude": rng.uniform(-40.0, -15.0, n),
            "longitude": rng.uniform(115.0, 150.0, n),
            "scan": rng.uniform(0.1, 2.0, n),
            "track": rng.uniform(0.1, 2.0, n),
            "month": rng.integers(1, 13, n),
            "hour": rng.integers(0, 24, n),
            "daynight": rng.choice(["D", "N"], n),
            "confidence_class": rng.choice(["low", "nominal", "high"], n),
        }
    )
    df.loc[0, "scan"] = np.nan
    df.loc[1, "daynight"] = np.nan
    return df


def test_fit_and_predict_runs():
    X = _make_sample_df(20)
    y = np.array([0, 1] * 10)
    pipe = build_pipeline(LogisticRegression(max_iter=1000))
    pipe.fit(X, y)
    assert len(pipe.predict(X)) == 20


def test_predict_proba_shape_and_range():
    X = _make_sample_df(20)
    y = np.array([0, 1] * 10)
    pipe = build_pipeline(LogisticRegression(max_iter=1000))
    pipe.fit(X, y)
    proba = pipe.predict_proba(X)
    assert proba.shape == (20, 2)
    assert np.all((proba >= 0.0) & (proba <= 1.0))


def test_unseen_category_ignored():
    X_train = _make_sample_df(20)
    y_train = np.array([0, 1] * 10)
    pipe = build_pipeline(LogisticRegression(max_iter=1000))
    pipe.fit(X_train, y_train)

    X_new = _make_sample_df(5)
    X_new.loc[0, "daynight"] = "X"
    assert len(pipe.predict(X_new)) == 5


def test_pipeline_step_names():
    pipe = build_pipeline(LogisticRegression(max_iter=1000))
    assert list(pipe.named_steps.keys()) == ["prep", "model"]
