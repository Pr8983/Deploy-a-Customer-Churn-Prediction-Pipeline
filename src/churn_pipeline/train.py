"""End-to-end training CLI for the customer churn prediction pipeline."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from typing import Any

import joblib
from sklearn.model_selection import train_test_split

from churn_pipeline.config import (
    ARTIFACTS_DIR,
    CV_FOLDS,
    DEFAULT_BUSINESS_ASSUMPTIONS,
    DEFAULT_DATA_PATH,
    EVALUATION_REPORT_PATH,
    MODEL_BUNDLE_PATH,
    RANDOM_STATE,
    TEST_SIZE,
)
from churn_pipeline.data import (
    clean_churn_dataframe,
    download_telco_dataset,
    load_raw_dataset,
    split_features_and_target,
)
from churn_pipeline.evaluate import evaluate_tuned_model, select_best_model
from churn_pipeline.modeling import get_model_specs, tune_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def run_training_pipeline(
    data_path: Path = DEFAULT_DATA_PATH,
    artifacts_dir: Path = ARTIFACTS_DIR,
    download_if_missing: bool = False,
    cv_folds: int = CV_FOLDS,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Execute data loading, cleaning, tuning, evaluation, and artifact export."""
    data_path = Path(data_path)
    artifacts_dir = Path(artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    if not data_path.exists() and download_if_missing:
        download_telco_dataset(output_path=data_path)

    raw_df = load_raw_dataset(data_path)
    cleaned_df = clean_churn_dataframe(raw_df, require_target=True)
    X, y = split_features_and_target(cleaned_df)

    logger.info(
        "Loaded %d cleaned records (churn rate: %.2f%%)",
        len(X),
        float(y.mean() * 100.0),
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    specs = get_model_specs(random_state=random_state)
    tuned_models: dict[str, Any] = {}
    evaluations: list[dict[str, Any]] = []

    for spec in specs:
        logger.info("Tuning %s with %d-fold stratified CV...", spec.name, cv_folds)
        search = tune_model(
            spec,
            X_train=X_train,
            y_train=y_train,
            cv_folds=cv_folds,
            random_state=random_state,
        )
        tuned_models[spec.name] = search.best_estimator_

        eval_result = evaluate_tuned_model(
            model_name=spec.name,
            best_estimator=search.best_estimator_,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            best_params=search.best_params_,
            best_cv_roc_auc=float(search.best_score_),
            cv_folds=cv_folds,
            random_state=random_state,
            assumptions=DEFAULT_BUSINESS_ASSUMPTIONS,
        )
        evaluations.append(eval_result)

        opt_biz = eval_result["test_at_optimal_threshold"]["business_impact"]
        logger.info(
            "%s -> CV ROC-AUC: %.4f | Test ROC-AUC: %.4f | Test PR-AUC: %.4f | "
            "Optimal Threshold: %.2f | Net Business Value: $%.2f",
            spec.name,
            eval_result["cv_roc_auc"],
            eval_result["test_roc_auc"],
            eval_result["test_pr_auc"],
            eval_result["optimal_threshold"],
            opt_biz["net_business_value"],
        )

    winner_eval = select_best_model(evaluations)
    winner_name = winner_eval["model_name"]
    winner_pipeline = tuned_models[winner_name]
    optimal_threshold = float(winner_eval["optimal_threshold"])

    logger.info(
        "Selected winning model: %s (Net Business Value: $%.2f, ROC-AUC: %.4f, PR-AUC: %.4f)",
        winner_name,
        winner_eval["test_at_optimal_threshold"]["business_impact"]["net_business_value"],
        winner_eval["test_roc_auc"],
        winner_eval["test_pr_auc"],
    )

    trained_at = datetime.now(timezone.utc).isoformat()
    report = {
        "trained_at_utc": trained_at,
        "dataset_path": str(data_path),
        "num_rows": int(len(X)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "churn_rate": round(float(y.mean()), 4),
        "business_assumptions": {
            "customer_ltv": DEFAULT_BUSINESS_ASSUMPTIONS.customer_ltv,
            "retention_success_rate": DEFAULT_BUSINESS_ASSUMPTIONS.retention_success_rate,
            "incentive_cost": DEFAULT_BUSINESS_ASSUMPTIONS.incentive_cost,
        },
        "selected_model": winner_name,
        "optimal_threshold": optimal_threshold,
        "models": evaluations,
    }

    bundle = {
        "pipeline": winner_pipeline,
        "model_name": winner_name,
        "optimal_threshold": optimal_threshold,
        "feature_columns": list(X.columns),
        "metrics": winner_eval,
        "trained_at_utc": trained_at,
    }

    bundle_path = artifacts_dir / MODEL_BUNDLE_PATH.name
    report_path = artifacts_dir / EVALUATION_REPORT_PATH.name
    joblib.dump(bundle, bundle_path)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    logger.info("Saved model bundle to %s", bundle_path)
    logger.info("Saved evaluation report to %s", report_path)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train, tune, evaluate, and export the customer churn model."
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help="Path to raw Telco churn CSV.",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=ARTIFACTS_DIR,
        help="Directory to write model bundle and evaluation report.",
    )
    parser.add_argument(
        "--download-if-missing",
        action="store_true",
        help="Download the public IBM Telco CSV if --data-path does not exist.",
    )
    parser.add_argument(
        "--cv-folds",
        type=int,
        default=CV_FOLDS,
        help="Number of stratified cross-validation folds.",
    )
    args = parser.parse_args()

    run_training_pipeline(
        data_path=args.data_path,
        artifacts_dir=args.artifacts_dir,
        download_if_missing=args.download_if_missing,
        cv_folds=args.cv_folds,
    )


if __name__ == "__main__":
    main()
