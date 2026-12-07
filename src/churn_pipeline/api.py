"""FastAPI REST service exposing the trained customer churn prediction pipeline."""

from __future__ import annotations

from contextlib import asynccontextmanager
import os
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request, status
import joblib
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator

from churn_pipeline.config import MODEL_BUNDLE_PATH, RAW_CATEGORICAL_COLUMNS, RAW_NUMERIC_COLUMNS
from churn_pipeline.data import clean_churn_dataframe

MODEL_INPUT_COLUMNS = RAW_NUMERIC_COLUMNS + RAW_CATEGORICAL_COLUMNS


class CustomerFeatures(BaseModel):
    """Input schema representing a single subscription customer's profile."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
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
                "TotalCharges": 269.55,
            }
        }
    )

    customerID: str | None = Field(default=None, description="Optional customer identifier.")
    gender: Literal["Male", "Female"] = Field(..., description="Customer gender.")
    SeniorCitizen: Literal[0, 1] = Field(..., description="1 if senior citizen, else 0.")
    Partner: Literal["Yes", "No"] = Field(..., description="Whether customer has a partner.")
    Dependents: Literal["Yes", "No"] = Field(..., description="Whether customer has dependents.")
    tenure: int = Field(..., ge=0, description="Months the customer has stayed with the company.")
    PhoneService: Literal["Yes", "No"] = Field(..., description="Whether customer has phone service.")
    MultipleLines: Literal["Yes", "No", "No phone service"] = Field(
        ..., description="Whether customer has multiple phone lines."
    )
    InternetService: Literal["DSL", "Fiber optic", "No"] = Field(
        ..., description="Customer internet service provider type."
    )
    OnlineSecurity: Literal["Yes", "No", "No internet service"] = Field(
        ..., description="Whether customer has online security add-on."
    )
    OnlineBackup: Literal["Yes", "No", "No internet service"] = Field(
        ..., description="Whether customer has online backup add-on."
    )
    DeviceProtection: Literal["Yes", "No", "No internet service"] = Field(
        ..., description="Whether customer has device protection add-on."
    )
    TechSupport: Literal["Yes", "No", "No internet service"] = Field(
        ..., description="Whether customer has tech support add-on."
    )
    StreamingTV: Literal["Yes", "No", "No internet service"] = Field(
        ..., description="Whether customer has streaming TV add-on."
    )
    StreamingMovies: Literal["Yes", "No", "No internet service"] = Field(
        ..., description="Whether customer has streaming movies add-on."
    )
    Contract: Literal["Month-to-month", "One year", "Two year"] = Field(
        ..., description="Contract term length."
    )
    PaperlessBilling: Literal["Yes", "No"] = Field(
        ..., description="Whether customer uses paperless billing."
    )
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ] = Field(..., description="Customer payment method.")
    MonthlyCharges: float = Field(..., ge=0.0, description="Current monthly charge ($).")
    TotalCharges: float | None = Field(
        default=None,
        ge=0.0,
        description="Cumulative charges ($); optional for new (tenure=0) customers.",
    )

    @field_validator("TotalCharges", mode="before")
    @classmethod
    def coerce_blank_total_charges(cls, value: Any) -> Any:
        """Treat blank whitespace strings as None so missing values impute cleanly."""
        if isinstance(value, str) and value.strip() == "":
            return None
        return value


class ChurnPredictionResponse(BaseModel):
    """Prediction response containing churn probability and binary decision."""

    customer_id: str | None = None
    churn_probability: float = Field(..., ge=0.0, le=1.0)
    churn_prediction: Literal[0, 1]
    churn_label: Literal["Yes", "No"]
    risk_tier: Literal["Low", "Medium", "High"]
    threshold_used: float
    model_name: str


class BatchPredictionRequest(BaseModel):
    """Batch prediction payload accepting multiple customer records."""

    customers: list[CustomerFeatures] = Field(..., min_length=1, max_length=1000)


class BatchPredictionResponse(BaseModel):
    """Batch prediction response with summary statistics."""

    predictions: list[ChurnPredictionResponse]
    total_customers: int
    predicted_churners: int


class HealthResponse(BaseModel):
    """Health check status payload."""

    status: str
    model_loaded: bool
    model_name: str | None = None


class ModelInfoResponse(BaseModel):
    """Metadata and validation performance of the deployed model."""

    model_name: str
    optimal_threshold: float
    trained_at_utc: str
    feature_columns: list[str]
    metrics: dict[str, Any]


def _classify_risk_tier(probability: float) -> Literal["Low", "Medium", "High"]:
    """Map churn probability to an actionable retention risk tier."""
    if probability >= 0.65:
        return "High"
    if probability >= 0.35:
        return "Medium"
    return "Low"


def _load_bundle(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(
            f"Model bundle not found at {path}. Run `python -m churn_pipeline.train` first."
        )
    return joblib.load(path)


def _get_bundle_or_503(request: Request) -> dict[str, Any]:
    bundle: dict[str, Any] | None = getattr(request.app.state, "model_bundle", None)
    if bundle is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Churn model bundle is not loaded. Train the pipeline first.",
        )
    return bundle


def _score_customers(
    customers: list[CustomerFeatures],
    bundle: dict[str, Any],
) -> list[ChurnPredictionResponse]:
    raw_records = [customer.model_dump() for customer in customers]
    customer_ids = [record.get("customerID") for record in raw_records]

    df = pd.DataFrame(raw_records)
    cleaned = clean_churn_dataframe(df, require_target=False)
    features_df = cleaned[MODEL_INPUT_COLUMNS]

    pipeline = bundle["pipeline"]
    threshold = float(bundle["optimal_threshold"])
    model_name = str(bundle["model_name"])

    probabilities = pipeline.predict_proba(features_df)[:, 1]
    responses: list[ChurnPredictionResponse] = []
    for cust_id, prob in zip(customer_ids, probabilities):
        prob_val = round(float(prob), 6)
        pred = 1 if prob_val >= threshold else 0
        responses.append(
            ChurnPredictionResponse(
                customer_id=cust_id,
                churn_probability=prob_val,
                churn_prediction=pred,
                churn_label="Yes" if pred == 1 else "No",
                risk_tier=_classify_risk_tier(prob_val),
                threshold_used=threshold,
                model_name=model_name,
            )
        )
    return responses


def create_app(bundle_path: Path | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    resolved_path = Path(
        bundle_path
        or os.getenv("CHURN_MODEL_BUNDLE_PATH")
        or MODEL_BUNDLE_PATH
    )

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        try:
            application.state.model_bundle = _load_bundle(resolved_path)
        except FileNotFoundError:
            application.state.model_bundle = None
        yield

    application = FastAPI(
        title="Customer Churn Prediction API",
        description=(
            "Production REST API serving a tuned Scikit-learn churn prediction pipeline "
            "with business-impact-optimized decision thresholding."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    @application.get("/health", response_model=HealthResponse, tags=["System"])
    def health_check(request: Request) -> HealthResponse:
        bundle = getattr(request.app.state, "model_bundle", None)
        return HealthResponse(
            status="ok" if bundle is not None else "degraded",
            model_loaded=bundle is not None,
            model_name=bundle["model_name"] if bundle is not None else None,
        )

    @application.get("/model-info", response_model=ModelInfoResponse, tags=["Model"])
    def model_info(request: Request) -> ModelInfoResponse:
        bundle = _get_bundle_or_503(request)
        return ModelInfoResponse(
            model_name=str(bundle["model_name"]),
            optimal_threshold=float(bundle["optimal_threshold"]),
            trained_at_utc=str(bundle["trained_at_utc"]),
            feature_columns=list(bundle["feature_columns"]),
            metrics=dict(bundle["metrics"]),
        )

    @application.post("/predict", response_model=ChurnPredictionResponse, tags=["Prediction"])
    def predict_churn(
        customer: CustomerFeatures,
        request: Request,
    ) -> ChurnPredictionResponse:
        bundle = _get_bundle_or_503(request)
        return _score_customers([customer], bundle)[0]

    @application.post(
        "/predict/batch",
        response_model=BatchPredictionResponse,
        tags=["Prediction"],
    )
    def predict_churn_batch(
        payload: BatchPredictionRequest,
        request: Request,
    ) -> BatchPredictionResponse:
        bundle = _get_bundle_or_503(request)
        predictions = _score_customers(payload.customers, bundle)
        predicted_churners = sum(p.churn_prediction for p in predictions)
        return BatchPredictionResponse(
            predictions=predictions,
            total_customers=len(predictions),
            predicted_churners=predicted_churners,
        )

    return application


app = create_app()
