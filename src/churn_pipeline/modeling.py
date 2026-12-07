"""Model definitions, pipeline construction, and cross-validated hyperparameter tuning."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from churn_pipeline.config import CV_FOLDS, RANDOM_STATE
from churn_pipeline.features import ChurnFeatureEngineer, build_preprocessor


@dataclass(frozen=True)
class ModelSpec:
    """Specification for a candidate classification model and its tuning grid."""

    name: str
    estimator: Any
    param_grid: dict[str, list[Any]]
    n_iter: int | None = None


def build_pipeline(classifier: Any) -> Pipeline:
    """Construct the full feature engineering, preprocessing, and classifier pipeline."""
    return Pipeline(
        steps=[
            ("features", ChurnFeatureEngineer()),
            ("preprocessor", build_preprocessor()),
            ("classifier", classifier),
        ]
    )


def get_model_specs(random_state: int = RANDOM_STATE) -> list[ModelSpec]:
    """Return candidate models (Logistic Regression, Random Forest, HistGradientBoosting)."""
    return [
        ModelSpec(
            name="logistic_regression",
            estimator=LogisticRegression(max_iter=2000, random_state=random_state),
            param_grid={
                "classifier__C": [0.05, 0.25, 1.0, 5.0],
                "classifier__class_weight": [None, "balanced"],
            },
            n_iter=None,  # Full grid search (8 combinations)
        ),
        ModelSpec(
            name="random_forest",
            estimator=RandomForestClassifier(random_state=random_state, n_jobs=-1),
            param_grid={
                "classifier__n_estimators": [150, 300],
                "classifier__max_depth": [6, 12, None],
                "classifier__min_samples_leaf": [2, 5],
                "classifier__class_weight": [None, "balanced_subsample"],
            },
            n_iter=12,
        ),
        ModelSpec(
            name="hist_gradient_boosting",
            estimator=HistGradientBoostingClassifier(random_state=random_state),
            param_grid={
                "classifier__learning_rate": [0.03, 0.08, 0.15],
                "classifier__max_iter": [150, 250],
                "classifier__max_depth": [3, 5, None],
                "classifier__min_samples_leaf": [20, 40],
                "classifier__l2_regularization": [0.0, 1.0],
            },
            n_iter=12,
        ),
    ]


def tune_model(
    spec: ModelSpec,
    X_train: Any,
    y_train: Any,
    cv_folds: int = CV_FOLDS,
    random_state: int = RANDOM_STATE,
) -> GridSearchCV | RandomizedSearchCV:
    """Tune a single model specification with stratified k-fold cross-validation."""
    pipeline = build_pipeline(spec.estimator)
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    scoring = {
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
        "f1": "f1",
    }

    total_combinations = math.prod(len(v) for v in spec.param_grid.values())
    if spec.n_iter is None or total_combinations <= spec.n_iter:
        search: GridSearchCV | RandomizedSearchCV = GridSearchCV(
            estimator=pipeline,
            param_grid=spec.param_grid,
            scoring=scoring,
            refit="roc_auc",
            cv=cv,
            n_jobs=-1,
            return_train_score=False,
        )
    else:
        search = RandomizedSearchCV(
            estimator=pipeline,
            param_distributions=spec.param_grid,
            n_iter=spec.n_iter,
            scoring=scoring,
            refit="roc_auc",
            cv=cv,
            n_jobs=-1,
            random_state=random_state,
            return_train_score=False,
        )

    search.fit(X_train, y_train)
    return search
