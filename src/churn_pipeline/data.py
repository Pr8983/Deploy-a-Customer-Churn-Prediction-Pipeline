"""Dataset acquisition, loading, and cleaning utilities for customer churn."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Tuple
import urllib.request

import numpy as np
import pandas as pd

from churn_pipeline.config import (
    DEFAULT_DATA_PATH,
    ID_COLUMN,
    RAW_CATEGORICAL_COLUMNS,
    RAW_NUMERIC_COLUMNS,
    TARGET_COLUMN,
    TELCO_DATASET_URL,
)

logger = logging.getLogger(__name__)


def download_telco_dataset(
    output_path: Path = DEFAULT_DATA_PATH,
    url: str = TELCO_DATASET_URL,
    timeout: int = 30,
) -> Path:
    """Download the public IBM Telco Customer Churn CSV to ``output_path``."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading churn dataset from %s to %s", url, output_path)
    with urllib.request.urlopen(url, timeout=timeout) as response:
        content = response.read()
    output_path.write_bytes(content)
    return output_path


def load_raw_dataset(path: Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load the raw churn CSV into a DataFrame."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Run `python scripts/prepare_data.py` "
            "or provide a valid --data-path."
        )
    return pd.read_csv(path)


def clean_churn_dataframe(
    df: pd.DataFrame,
    require_target: bool = True,
) -> pd.DataFrame:
    """Clean raw customer churn records while preserving pipeline-imputed NaNs.

    Steps performed:
    - Strip leading/trailing whitespace on object/string columns and convert
      blank strings into missing values (``np.nan``).
    - Drop duplicate ``customerID`` records and remove ``customerID``.
    - Coerce numerical columns (notably ``TotalCharges``) to numeric types.
    - Clip impossible negative numeric values to missing so the imputer handles them.
    - Normalize the binary ``Churn`` target (``Yes``/``1`` -> ``1``, ``No``/``0`` -> ``0``)
      and drop rows lacking a valid target when ``require_target`` is True.
    """
    cleaned = df.copy()

    string_cols = cleaned.select_dtypes(include=["object", "string"]).columns
    for col in string_cols:
        cleaned[col] = cleaned[col].astype("string").str.strip()
        cleaned[col] = cleaned[col].replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})

    if ID_COLUMN in cleaned.columns:
        cleaned = cleaned.drop_duplicates(subset=[ID_COLUMN], keep="first")
        cleaned = cleaned.drop(columns=[ID_COLUMN])

    for col in RAW_NUMERIC_COLUMNS:
        if col in cleaned.columns:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce").astype("float64")

    if "tenure" in cleaned.columns:
        cleaned.loc[cleaned["tenure"] < 0, "tenure"] = np.nan
    if "MonthlyCharges" in cleaned.columns:
        cleaned.loc[cleaned["MonthlyCharges"] < 0, "MonthlyCharges"] = np.nan
    if "TotalCharges" in cleaned.columns:
        cleaned.loc[cleaned["TotalCharges"] < 0, "TotalCharges"] = np.nan

    # When tenure is 0 and TotalCharges is blank (a known quirk in Telco data),
    # fill TotalCharges as 0.0; any other missing numerical values are imputed by
    # SimpleImputer inside the scikit-learn pipeline to avoid data leakage.
    if {"tenure", "TotalCharges"}.issubset(cleaned.columns):
        zero_tenure_mask = (cleaned["tenure"] == 0) & cleaned["TotalCharges"].isna()
        cleaned.loc[zero_tenure_mask, "TotalCharges"] = 0.0

    for col in RAW_CATEGORICAL_COLUMNS:
        if col in cleaned.columns:
            cleaned[col] = cleaned[col].astype(object).where(cleaned[col].notna(), np.nan)

    if TARGET_COLUMN in cleaned.columns:
        target_map = {
            "yes": 1,
            "1": 1,
            "true": 1,
            "no": 0,
            "0": 0,
            "false": 0,
        }
        normalized_target = (
            cleaned[TARGET_COLUMN]
            .astype("string")
            .str.strip()
            .str.lower()
            .map(target_map)
        )
        cleaned[TARGET_COLUMN] = normalized_target
        if require_target:
            cleaned = cleaned.dropna(subset=[TARGET_COLUMN]).copy()
            cleaned[TARGET_COLUMN] = cleaned[TARGET_COLUMN].astype(int)
    elif require_target:
        raise ValueError(f"Expected target column '{TARGET_COLUMN}' in dataset.")

    return cleaned.reset_index(drop=True)


def split_features_and_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Separate feature columns from the binary churn target."""
    feature_cols = RAW_NUMERIC_COLUMNS + RAW_CATEGORICAL_COLUMNS
    missing_cols = [c for c in feature_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing required feature columns: {missing_cols}")
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Dataset is missing target column: {TARGET_COLUMN}")
    return df[feature_cols].copy(), df[TARGET_COLUMN].astype(int).copy()
