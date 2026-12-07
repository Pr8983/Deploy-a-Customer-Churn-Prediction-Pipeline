"""Integration tests for the FastAPI churn prediction service."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from churn_pipeline.api import create_app
from churn_pipeline.train import run_training_pipeline
from scripts.prepare_data import generate_telco_sample_csv


def _sample_customer_payload() -> dict:
    return {
        "customerID": "7590-VHVEG",
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 3,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 89.85,
        "TotalCharges": " ",
    }


def test_api_returns_503_when_bundle_missing(tmp_path: Path) -> None:
    app = create_app(bundle_path=tmp_path / "missing.joblib")
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["model_loaded"] is False

        pred = client.post("/predict", json=_sample_customer_payload())
        assert pred.status_code == 503


def test_api_predict_and_batch_endpoints(tmp_path: Path) -> None:
    csv_path = tmp_path / "telco_sample.csv"
    artifacts_dir = tmp_path / "artifacts"
    generate_telco_sample_csv(output_path=csv_path, n_rows=250, seed=7)
    run_training_pipeline(data_path=csv_path, artifacts_dir=artifacts_dir, cv_folds=2)

    app = create_app(bundle_path=artifacts_dir / "churn_model_bundle.joblib")
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["model_loaded"] is True

        info = client.get("/model-info")
        assert info.status_code == 200
        assert "optimal_threshold" in info.json()

        single = client.post("/predict", json=_sample_customer_payload())
        assert single.status_code == 200
        body = single.json()
        assert 0.0 <= body["churn_probability"] <= 1.0
        assert body["churn_prediction"] in (0, 1)
        assert body["churn_label"] in ("Yes", "No")
        assert body["risk_tier"] in ("Low", "Medium", "High")

        batch = client.post(
            "/predict/batch",
            json={"customers": [_sample_customer_payload(), _sample_customer_payload()]},
        )
        assert batch.status_code == 200
        batch_body = batch.json()
        assert batch_body["total_customers"] == 2
        assert len(batch_body["predictions"]) == 2
