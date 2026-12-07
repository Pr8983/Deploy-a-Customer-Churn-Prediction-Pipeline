"""Model evaluation metrics, threshold tuning, and business impact selection."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from churn_pipeline.config import (
    BusinessAssumptions,
    CV_FOLDS,
    DEFAULT_BUSINESS_ASSUMPTIONS,
    RANDOM_STATE,
)


def compute_business_impact(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    assumptions: BusinessAssumptions = DEFAULT_BUSINESS_ASSUMPTIONS,
) -> dict[str, float | int]:
    """Calculate financial retention campaign impact from binary predictions."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    targeted = int(tp + fp)
    expected_saves = float(tp * assumptions.retention_success_rate)
    gross_revenue_saved = float(expected_saves * assumptions.customer_ltv)
    campaign_cost = float(targeted * assumptions.incentive_cost)
    net_business_value = float(gross_revenue_saved - campaign_cost)
    roi_pct = float((net_business_value / campaign_cost) * 100.0) if campaign_cost > 0 else 0.0
    churn_capture_rate = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0

    return {
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "targeted_customers": targeted,
        "expected_customers_saved": round(expected_saves, 2),
        "gross_revenue_saved": round(gross_revenue_saved, 2),
        "campaign_cost": round(campaign_cost, 2),
        "net_business_value": round(net_business_value, 2),
        "roi_pct": round(roi_pct, 2),
        "churn_capture_rate": round(churn_capture_rate, 4),
    }


def find_optimal_business_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    assumptions: BusinessAssumptions = DEFAULT_BUSINESS_ASSUMPTIONS,
) -> tuple[float, dict[str, float | int]]:
    """Find the probability threshold maximizing expected net business value."""
    thresholds = np.round(np.arange(0.10, 0.91, 0.01), 2)
    best_threshold = 0.50
    best_net_value = -np.inf
    best_f1 = -1.0
    best_impact: dict[str, float | int] = {}

    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)

    for threshold in thresholds:
        preds = (y_prob_arr >= threshold).astype(int)
        impact = compute_business_impact(y_true_arr, preds, assumptions=assumptions)
        net_val = float(impact["net_business_value"])
        f1 = float(f1_score(y_true_arr, preds, zero_division=0))

        is_better = net_val > best_net_value or (
            np.isclose(net_val, best_net_value) and f1 > best_f1
        )
        if is_better:
            best_net_value = net_val
            best_f1 = f1
            best_threshold = float(threshold)
            best_impact = impact

    return best_threshold, best_impact


def _classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    assumptions: BusinessAssumptions,
) -> dict[str, Any]:
    """Compute threshold-dependent classification and business metrics."""
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "business_impact": compute_business_impact(y_true, y_pred, assumptions=assumptions),
    }


def evaluate_tuned_model(
    model_name: str,
    best_estimator: Any,
    X_train: Any,
    y_train: Any,
    X_test: Any,
    y_test: Any,
    best_params: dict[str, Any],
    best_cv_roc_auc: float,
    cv_folds: int = CV_FOLDS,
    random_state: int = RANDOM_STATE,
    assumptions: BusinessAssumptions = DEFAULT_BUSINESS_ASSUMPTIONS,
) -> dict[str, Any]:
    """Optimize threshold via OOF CV predictions and evaluate on the held-out test set."""
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    oof_probs = cross_val_predict(
        clone(best_estimator),
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=-1,
    )[:, 1]
    optimal_threshold, oof_business_impact = find_optimal_business_threshold(
        np.asarray(y_train),
        oof_probs,
        assumptions=assumptions,
    )

    y_test_arr = np.asarray(y_test, dtype=int)
    test_probs = best_estimator.predict_proba(X_test)[:, 1]
    roc_auc = float(roc_auc_score(y_test_arr, test_probs))
    pr_auc = float(average_precision_score(y_test_arr, test_probs))

    default_metrics = _classification_metrics(y_test_arr, test_probs, 0.50, assumptions)
    optimal_metrics = _classification_metrics(
        y_test_arr, test_probs, optimal_threshold, assumptions
    )

    return {
        "model_name": model_name,
        "best_params": {k: (v if isinstance(v, (str, int, float, bool)) or v is None else str(v)) for k, v in best_params.items()},
        "cv_roc_auc": round(float(best_cv_roc_auc), 4),
        "test_roc_auc": round(roc_auc, 4),
        "test_pr_auc": round(pr_auc, 4),
        "optimal_threshold": round(float(optimal_threshold), 2),
        "oof_net_business_value": oof_business_impact["net_business_value"],
        "test_at_default_threshold": default_metrics,
        "test_at_optimal_threshold": optimal_metrics,
    }


def select_best_model(evaluations: list[dict[str, Any]]) -> dict[str, Any]:
    """Select the model delivering the highest test Net Business Value (PR-AUC/ROC-AUC tie-break)."""
    if not evaluations:
        raise ValueError("No model evaluations provided for selection.")

    return max(
        evaluations,
        key=lambda item: (
            item["test_at_optimal_threshold"]["business_impact"]["net_business_value"],
            item["test_pr_auc"],
            item["test_roc_auc"],
        ),
    )
