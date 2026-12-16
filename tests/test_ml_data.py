"""Tests for src/ml/data.py (Person 1)."""
from decimal import Decimal

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.ml.data import FEATURES, RANDOM_STATE, prepare_data, split_data


def make_df(n: int = 20) -> pd.DataFrame:
    """Small fake fire_alerts table (same columns as the real one), with one
    duplicate row and one row with missing frp."""
    rng = np.random.default_rng(0)
    times = pd.date_range("2026-10-13 03:42", periods=n, freq="7h")
    df = pd.DataFrame(
        {
            "id": range(1, n + 1),
            "latitude": rng.uniform(-40, -10, n).round(4),
            "longitude": rng.uniform(115, 150, n).round(4),
            "bright_ti4": rng.uniform(300, 360, n),
            "scan": rng.uniform(0.3, 0.6, n),
            "track": rng.uniform(0.3, 0.6, n),
            "acq_date": times.strftime("%Y-%m-%d"),
            "acq_time": times.strftime("%H%M").astype(int),  # 342 means 03:42
            "confidence": rng.choice(["l", "n", "h"], n),
            "bright_ti5": rng.uniform(280, 300, n),
            "frp": rng.uniform(1, 100, n),
            "daynight": rng.choice(["D", "N"], n),
        }
    )
    df.loc[5, "frp"] = np.nan                                 # missing frp
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)     # duplicate of row 0
    return df


def test_duplicates_and_missing_frp_removed():
    raw = make_df()
    out = prepare_data(raw)
    assert len(raw) == 21
    assert len(out) == 19                  # minus 1 duplicate, minus 1 missing frp
    assert out["frp"].notna().all()
    assert not out.duplicated(subset=["latitude", "longitude", "acq_datetime"]).any()


def test_month_and_hour_created():
    out = prepare_data(make_df())
    assert {"month", "hour"} <= set(out.columns)
    assert out.loc[0, "month"] == 10
    assert out.loc[0, "hour"] == 3         # acq_time 342 -> 03:42 UTC
    assert out["hour"].between(0, 23).all()


def test_confidence_class_and_decimal_columns():
    raw = make_df()
    raw["frp"] = raw["frp"].map(lambda v: v if pd.isna(v) else Decimal(str(round(v, 2))))
    out = prepare_data(raw)
    assert set(out["confidence_class"]) <= {"low", "nominal", "high"}
    assert out["frp"].dtype.kind == "f"    # Decimal from the database became float


def test_split_shapes_and_no_leaky_columns():
    df = prepare_data(make_df())
    X_train, X_test, y_train, y_test, thr = split_data(df)
    assert len(X_train) + len(X_test) == len(df)
    assert list(X_train.columns) == FEATURES
    for col in ["frp", "bright_ti4", "bright_ti5"]:
        assert col not in X_train.columns
    assert set(y_train.unique()) <= {0, 1}


def test_threshold_uses_training_rows_only():
    df = prepare_data(make_df())
    _, _, _, _, thr_before = split_data(df)

    _, test = train_test_split(df, test_size=0.2, random_state=RANDOM_STATE)
    changed = df.copy()
    changed.loc[test.index, "frp"] = 99999.0   # change only the test rows

    _, _, _, _, thr_after = split_data(changed)
    assert thr_before == thr_after
