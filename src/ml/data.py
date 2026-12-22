"""Data loading, cleaning and splitting for the ML pipeline (Person 1).

Adapted to the real Project 1 database:
- connection uses DB_HOST / DB_PORT / DB_NAME / DB_USER / DB_PASSWORD (same as
  scripts/etl_pipeline.py); DATABASE_URL is used instead if it is set,
- acq_datetime is built from acq_date + acq_time (FIRMS gives time as HHMM),
- confidence_class is built from the FIRMS confidence column,
- bright_ti4 / bright_ti5 (brightness) are never used as features.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

try:  # optional, so tests can run without a .env file
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

TABLE = "fire_alerts"  # change if your table has another name
CSV_CACHE = Path("data/processed/fires.csv")

FEATURES_NUM = ["latitude", "longitude", "scan", "track", "month", "hour"]
FEATURES_CAT = ["daynight", "confidence_class"]
FEATURES = FEATURES_NUM + FEATURES_CAT
DEDUP_KEYS = ["latitude", "longitude", "acq_datetime"]
LEAKY_COLUMNS = ["brightness", "brightness_2", "bright_ti4", "bright_ti5"]
NUMERIC_COLUMNS = ["latitude", "longitude", "scan", "track", "frp"]
RANDOM_STATE = 42

_CONF_MAP = {"l": "low", "low": "low", "n": "nominal", "nominal": "nominal",
             "h": "high", "high": "high"}


def _conninfo() -> str:
    """Connection string from DATABASE_URL, or from the DB_* settings in .env."""
    if os.environ.get("DATABASE_URL"):
        return os.environ["DATABASE_URL"]
    return (
        f"host={os.environ['DB_HOST']} port={os.environ.get('DB_PORT', '5432')} "
        f"dbname={os.environ['DB_NAME']} user={os.environ['DB_USER']} "
        f"password={os.environ['DB_PASSWORD']}"
        f"password={os.environ['DB_PASSWORD']} sslmode=require"
    )


def load_fire_data(use_cache: bool = False) -> pd.DataFrame:
    """Load fire rows from the database (or from the local CSV cache)."""
    if use_cache and CSV_CACHE.exists():
        return pd.read_csv(CSV_CACHE)

    import psycopg  # imported here so the module loads without a database driver

    with psycopg.connect(_conninfo(), prepare_threshold=None) as conn, conn.cursor() as cur:
        cur.execute(f"SELECT * FROM {TABLE}")
        cols = [d.name for d in cur.description]
        df = pd.DataFrame(cur.fetchall(), columns=cols)

    CSV_CACHE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CSV_CACHE, index=False)
    return df


def _build_acq_datetime(df: pd.DataFrame) -> pd.Series:
    """acq_date (YYYY-MM-DD) + acq_time (HHMM, e.g. 342 -> 03:42) as UTC datetime."""
    if "acq_datetime" in df.columns:
        return pd.to_datetime(df["acq_datetime"], utc=True, errors="coerce")
    date = pd.to_datetime(df["acq_date"], errors="coerce").dt.strftime("%Y-%m-%d")
    t = (
        df["acq_time"].astype(str).str.replace(":", "", regex=False)
        .str.split(".").str[0].str.zfill(4)
    )
    return pd.to_datetime(
        date + " " + t.str[:2] + ":" + t.str[2:4], format="%Y-%m-%d %H:%M",
        utc=True, errors="coerce",
    )


def _confidence_class(conf: pd.Series) -> pd.Series:
    """FIRMS confidence -> low / nominal / high.

    VIIRS gives l / n / h; MODIS gives 0-100 (<30 low, 30-79 nominal, >=80 high).
    """
    text = conf.astype(str).str.strip().str.lower().map(_CONF_MAP)
    num = pd.to_numeric(conf, errors="coerce")
    binned = pd.cut(num, bins=[-np.inf, 30, 80, np.inf], right=False,
                    labels=["low", "nominal", "high"]).astype(object)
    return text.where(text.notna(), binned)


def prepare_data(df: pd.DataFrame) -> pd.DataFrame:
    """Drop duplicates, add month and hour, keep rows that have frp."""
    df = df.copy()
    for col in NUMERIC_COLUMNS:  # NUMERIC columns arrive as Decimal from psycopg
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df["acq_datetime"] = _build_acq_datetime(df)
    if "confidence_class" not in df.columns:
        df["confidence_class"] = _confidence_class(df["confidence"])

    df = df.dropna(subset=["frp", "acq_datetime"])
    df = df.drop_duplicates(subset=DEDUP_KEYS).copy()
    df["month"] = df["acq_datetime"].dt.month
    df["hour"] = df["acq_datetime"].dt.hour
    for col in FEATURES_CAT:
        df[col] = df[col].astype("object").where(df[col].notna(), np.nan)
    return df.reset_index(drop=True)


def split_data(df: pd.DataFrame):
    """Split first, then compute the threshold from the training rows only."""
    train, test = train_test_split(df, test_size=0.2, random_state=RANDOM_STATE)
    thr = float(train["frp"].quantile(0.75))
    y_train = (train["frp"] >= thr).astype(int)
    y_test = (test["frp"] >= thr).astype(int)
    return train[FEATURES], test[FEATURES], y_train, y_test, thr
