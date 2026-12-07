"""Unit tests for data cleaning and engineered churn features."""

from __future__ import annotations

import numpy as np
import pandas as pd

from churn_pipeline.data import clean_churn_dataframe, split_features_and_target
from churn_pipeline.features import ChurnFeatureEngineer, build_preprocessor


def _sample_raw_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "customerID": "0001-A",
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "No",
                "tenure": 0,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "DSL",
                "OnlineSecurity": "Yes",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Credit card (automatic)",
                "MonthlyCharges": 55.0,
                "TotalCharges": "   ",
                "Churn": "No",
            },
            {
                "customerID": "0002-B",
                "gender": "Male",
                "SeniorCitizen": 1,
                "Partner": "No",
                "Dependents": "No",
                "tenure": 10,
                "PhoneService": "Yes",
                "MultipleLines": "Yes",
                "InternetService": "Fiber optic",
                "OnlineSecurity": "No",
                "OnlineBackup": "Yes",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "Yes",
                "StreamingMovies": "Yes",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 100.0,
                "TotalCharges": "800.00",
                "Churn": "Yes",
            },
            {
                "customerID": "0002-B",  # Duplicate ID should be dropped
                "gender": "Male",
                "SeniorCitizen": 1,
                "Partner": "No",
                "Dependents": "No",
                "tenure": 10,
                "PhoneService": "Yes",
                "MultipleLines": "Yes",
                "InternetService": "Fiber optic",
                "OnlineSecurity": "No",
                "OnlineBackup": "Yes",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "Yes",
                "StreamingMovies": "Yes",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 100.0,
                "TotalCharges": "800.00",
                "Churn": "Yes",
            },
        ]
    )


def test_clean_churn_dataframe_handles_blank_total_charges_and_duplicates() -> None:
    cleaned = clean_churn_dataframe(_sample_raw_df(), require_target=True)
    assert len(cleaned) == 2
    assert "customerID" not in cleaned.columns
    assert cleaned.loc[0, "TotalCharges"] == 0.0
    assert cleaned["Churn"].tolist() == [0, 1]


def test_feature_engineer_creates_expected_columns_and_values() -> None:
    cleaned = clean_churn_dataframe(_sample_raw_df(), require_target=True)
    X, _ = split_features_and_target(cleaned)

    engineer = ChurnFeatureEngineer()
    transformed = engineer.fit_transform(X)

    expected_cols = {
        "avg_monthly_spend",
        "charge_ratio",
        "tenure_group",
        "num_active_services",
        "is_auto_pay",
        "has_support_bundle",
    }
    assert expected_cols.issubset(transformed.columns)

    # Row 0: tenure=0 -> avg_monthly_spend=0.0, charge_ratio=1.0, auto_pay=1, support=1
    assert transformed.loc[0, "avg_monthly_spend"] == 0.0
    assert transformed.loc[0, "charge_ratio"] == 1.0
    assert transformed.loc[0, "tenure_group"] == "0-12m"
    assert transformed.loc[0, "is_auto_pay"] == 1.0
    assert transformed.loc[0, "has_support_bundle"] == 1.0

    # Row 1: tenure=10, TotalCharges=800 -> avg=80, Monthly=100 -> charge_ratio=1.25
    assert np.isclose(transformed.loc[1, "avg_monthly_spend"], 80.0)
    assert np.isclose(transformed.loc[1, "charge_ratio"], 1.25)
    assert transformed.loc[1, "is_auto_pay"] == 0.0
    assert transformed.loc[1, "has_support_bundle"] == 0.0


def test_preprocessor_outputs_finite_encoded_matrix() -> None:
    cleaned = clean_churn_dataframe(_sample_raw_df(), require_target=True)
    X, _ = split_features_and_target(cleaned)
    X_feat = ChurnFeatureEngineer().fit_transform(X)
    matrix = build_preprocessor().fit_transform(X_feat)
    assert matrix.shape[0] == 2
    assert np.isfinite(matrix).all()
