"""End-to-end training and business impact evaluation tests."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np

from churn_pipeline.evaluate import compute_business_impact, find_optimal_business_threshold
from churn_pipeline.train import run_training_pipeline
from scripts.prepare_data import generate_telco_sample_csv


def test_business_impact_and_threshold_optimization() -> None:
    y_true = np.array([1, 1, 0, 0, 1, 0])
    y_prob = np.array([0.85, 0.70, 0.20, 0.15, 0.60, 0.30])
    threshold, impact = find_optimal_business_threshold(y_true, y_prob)
    assert 0.10 <= threshold <= 0.90
    assert impact["net_business_value"] > 0

    zero_impact = compute_business_impact(y_true, np.zeros_like(y_true))
    assert zero_impact["net_business_value"] == 0.0


def test_end_to_end_training_creates_artifacts(tmp_path: Path) -> None:
    csv_path = tmp_path / "telco_sample.csv"
    artifacts_dir = tmp_path / "artifacts"
    generate_telco_sample_csv(output_path=csv_path, n_rows=300, seed=123)

    report = run_training_pipeline(
        data_path=csv_path,
        artifacts_dir=artifacts_dir,
        cv_folds=2,
    )

    assert report["selected_model"] in {
        "logistic_regression",
        "random_forest",
        "hist_gradient_boosting",
    }
    assert len(report["models"]) == 3
    bundle_path = artifacts_dir / "churn_model_bundle.joblib"
    report_path = artifacts_dir / "evaluation_report.json"
    assert bundle_path.exists()
    assert report_path.exists()

    bundle = joblib.load(bundle_path)
    assert "pipeline" in bundle
    assert 0.10 <= bundle["optimal_threshold"] <= 0.90
