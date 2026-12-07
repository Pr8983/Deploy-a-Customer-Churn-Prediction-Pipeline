"""Feature engineering and scikit-learn preprocessing transformers."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from churn_pipeline.config import (
    ALL_CATEGORICAL_COLUMNS,
    ALL_NUMERIC_COLUMNS,
    SERVICE_COLUMNS,
)


class ChurnFeatureEngineer(BaseEstimator, TransformerMixin):
    """Create domain-specific customer churn features inside an sklearn Pipeline.

    Engineered features:
    - ``avg_monthly_spend``: Historical average monthly spend (``TotalCharges / max(tenure, 1)``).
    - ``charge_ratio``: Current ``MonthlyCharges`` relative to ``avg_monthly_spend`` (price shock signal).
    - ``tenure_group``: Lifecycle bucket (``0-12m``, ``13-24m``, ``25-48m``, ``49m+``).
    - ``num_active_services``: Count of active subscribed services (stickiness signal).
    - ``is_auto_pay``: Indicator for automatic payment methods.
    - ``has_support_bundle``: Indicator for having OnlineSecurity or TechSupport.
    """

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "ChurnFeatureEngineer":
        """Stateless transformer; records expected feature names if available."""
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return a copy of ``X`` augmented with engineered churn features."""
        df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)

        tenure = pd.to_numeric(df["tenure"], errors="coerce").astype("float64")
        monthly = pd.to_numeric(df["MonthlyCharges"], errors="coerce").astype("float64")
        total = pd.to_numeric(df["TotalCharges"], errors="coerce").astype("float64")

        # 1. Average historical monthly spend
        safe_tenure = tenure.clip(lower=1.0)
        avg_spend = total / safe_tenure
        avg_spend = avg_spend.where(total.notna() & tenure.notna(), np.nan)
        df["avg_monthly_spend"] = avg_spend

        # 2. Current monthly bill vs historical average spend
        charge_ratio = pd.Series(np.nan, index=df.index, dtype="float64")
        valid_ratio = monthly.notna() & avg_spend.notna()
        positive_spend = valid_ratio & (avg_spend > 0)
        zero_spend = valid_ratio & (avg_spend <= 0)
        charge_ratio.loc[positive_spend] = monthly.loc[positive_spend] / avg_spend.loc[positive_spend]
        charge_ratio.loc[zero_spend] = 1.0
        df["charge_ratio"] = charge_ratio

        # 3. Lifecycle tenure bucket
        tenure_bins = [-0.01, 12.0, 24.0, 48.0, np.inf]
        tenure_labels = ["0-12m", "13-24m", "25-48m", "49m+"]
        tenure_group = pd.cut(
            tenure,
            bins=tenure_bins,
            labels=tenure_labels,
        ).astype(object)
        df["tenure_group"] = tenure_group.where(tenure_group.notna(), np.nan)

        # 4. Active service count (core + add-ons)
        service_count = pd.Series(0, index=df.index, dtype="float64")
        for col in SERVICE_COLUMNS:
            if col in df.columns:
                service_count += (
                    df[col].astype("string").str.strip().str.lower() == "yes"
                ).astype("float64")
        if "InternetService" in df.columns:
            internet_norm = df["InternetService"].astype("string").str.strip().str.lower()
            has_internet = internet_norm.notna() & (internet_norm != "no")
            service_count += has_internet.astype("float64")
        df["num_active_services"] = service_count

        # 5. Automatic payment indicator
        if "PaymentMethod" in df.columns:
            payment_norm = df["PaymentMethod"].astype("string").str.strip().str.lower()
            df["is_auto_pay"] = payment_norm.str.contains("automatic", na=False).astype("float64")
        else:
            df["is_auto_pay"] = 0.0

        # 6. Support/security stickiness indicator
        sec_yes = (
            df["OnlineSecurity"].astype("string").str.strip().str.lower() == "yes"
            if "OnlineSecurity" in df.columns
            else pd.Series(False, index=df.index)
        )
        tech_yes = (
            df["TechSupport"].astype("string").str.strip().str.lower() == "yes"
            if "TechSupport" in df.columns
            else pd.Series(False, index=df.index)
        )
        df["has_support_bundle"] = (sec_yes | tech_yes).astype("float64")

        return df


def build_preprocessor(
    numeric_columns: list[str] | None = None,
    categorical_columns: list[str] | None = None,
) -> ColumnTransformer:
    """Build the ColumnTransformer for missing-value imputation, scaling, and one-hot encoding."""
    num_cols = numeric_columns or ALL_NUMERIC_COLUMNS
    cat_cols = categorical_columns or ALL_CATEGORICAL_COLUMNS

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, num_cols),
            ("cat", categorical_transformer, cat_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )
