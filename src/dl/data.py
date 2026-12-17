"""Data preparation for the PyTorch model (Project 3).

Reuses the Project 2 data layer, so the held-out test set is exactly the same rows
that the Random Forest was evaluated on. A validation set is carved out of the
training rows only; the test set is never used for tuning.
"""
from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import train_test_split

from src.ml.data import load_fire_data, prepare_data, split_data
from src.ml.pipeline import build_preprocessor

SEED = 42


@dataclass
class DLData:
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    preprocessor: object  # fitted on the training rows only
    feature_names: list
    threshold_frp: float

    @property
    def n_features(self) -> int:
        return int(self.X_train.shape[1])


def _dense(a) -> np.ndarray:
    return a.toarray() if hasattr(a, "toarray") else np.asarray(a)


def make_dl_data(df, val_size: float = 0.2, seed: int = SEED) -> DLData:
    """Split, fit the preprocessor on the training part, and return float32 arrays."""
    X_tr_full, X_test, y_tr_full, y_test, thr = split_data(df)
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_tr_full, y_tr_full, test_size=val_size, random_state=seed, stratify=y_tr_full
    )
    prep = build_preprocessor()
    a_tr = _dense(prep.fit_transform(X_tr)).astype(np.float32)  # fit on train only
    a_val = _dense(prep.transform(X_val)).astype(np.float32)
    a_test = _dense(prep.transform(X_test)).astype(np.float32)
    return DLData(
        X_train=a_tr, y_train=np.asarray(y_tr, dtype=np.float32),
        X_val=a_val, y_val=np.asarray(y_val, dtype=np.float32),
        X_test=a_test, y_test=np.asarray(y_test, dtype=np.float32),
        preprocessor=prep,
        feature_names=list(prep.get_feature_names_out()),
        threshold_frp=float(thr),
    )


def load_dl_data(val_size: float = 0.2, seed: int = SEED) -> DLData:
    """Load data/processed/fires.csv through the Project 2 data layer."""
    df = prepare_data(load_fire_data(use_cache=True))
    return make_dl_data(df, val_size=val_size, seed=seed)