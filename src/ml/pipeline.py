"""Preprocessing and Pipeline builders."""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.ml.data import FEATURES_CAT, FEATURES_NUM


def build_preprocessor() -> ColumnTransformer:
    num = Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
        ]
    )
    cat = Pipeline(
        [
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("oh", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        [
            ("num", num, FEATURES_NUM),
            ("cat", cat, FEATURES_CAT),
        ]
    )


def build_pipeline(model) -> Pipeline:
    """Preprocessing and model in one Pipeline (step names: prep, model)."""
    return Pipeline([("prep", build_preprocessor()), ("model", model)])
