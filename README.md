# Customer Churn Prediction Pipeline & FastAPI Service

An end-to-end supervised machine learning pipeline that cleans subscription customer data, engineers domain-specific churn features, trains and cross-validates multiple classification models, selects the optimal model and probability threshold based on financial business impact, and exposes predictions via a FastAPI REST service.

## Project Structure

```text
customer-churn-pipeline/
├── data/raw/                   # Telco churn CSV dataset
├── artifacts/                  # Trained model bundle (.joblib) and evaluation report (.json)
├── scripts/
│   └── prepare_data.py         # Generate offline Telco-schema dataset or download IBM Telco CSV
├── src/churn_pipeline/
│   ├── config.py               # Schema constants, paths, and business impact assumptions
│   ├── data.py                 # Dataset loading and cleaning (missing values, types, target)
│   ├── features.py             # Custom ChurnFeatureEngineer + ColumnTransformer preprocessor
│   ├── modeling.py             # Pipeline builder and CV hyperparameter tuning (3 models)
│   ├── evaluate.py             # ROC-AUC, PR-AUC, OOF threshold tuning, business impact scoring
│   ├── train.py                # End-to-end CLI training entrypoint
│   └── api.py                  # FastAPI REST service (/health, /model-info, /predict, /predict/batch)
├── tests/
│   ├── test_features.py        # Unit tests for data cleaning and engineered features
│   ├── test_pipeline.py        # End-to-end training & business evaluation tests
│   └── test_api.py             # FastAPI endpoint integration tests
├── pyproject.toml
└── requirements.txt
```

## Setup

Create and activate the virtual environment, then install dependencies:

```powershell
uv venv .venv
.\.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
pip install -e .
```

*(Alternatively, with standard `pip`: `python -m venv .venv`, activate it, `pip install -r requirements.txt`, and `pip install -e .`.)*

## 1. Prepare Dataset

A 7,043-row Telco-schema dataset with realistic churn drivers and missing/blank `TotalCharges` edge cases is generated at `data/raw/telco_churn.csv`.

To regenerate it offline or download the public IBM Telco Customer Churn CSV:

```powershell
# Offline Telco-schema sample dataset
python scripts/prepare_data.py

# Or download the public IBM Telco Customer Churn CSV
python scripts/prepare_data.py --download
```

## 2. Feature Engineering & Preprocessing

Implemented inside the Scikit-learn `Pipeline` (`src/churn_pipeline/features.py`) to prevent data leakage and guarantee identical training and inference behavior:

- **Cleaning (`src/churn_pipeline/data.py`)**: Trims whitespace, converts blank strings (such as `" "` in `TotalCharges`) to `NaN`, fills `TotalCharges = 0.0` when `tenure == 0`, removes duplicate `customerID` records, and normalizes `Churn` (`Yes`/`No` -> `1`/`0`).
- **Engineered Features (`ChurnFeatureEngineer`)**:
  1. `avg_monthly_spend`: `TotalCharges / max(tenure, 1)`
  2. `charge_ratio`: `MonthlyCharges / avg_monthly_spend` (detects recent price increases)
  3. `tenure_group`: Lifecycle bucket (`0-12m`, `13-24m`, `25-48m`, `49m+`)
  4. `num_active_services`: Count of subscribed core and add-on services
  5. `is_auto_pay`: Binary indicator for automatic payment methods
  6. `has_support_bundle`: Binary indicator for `OnlineSecurity` or `TechSupport`
- **Preprocessing (`ColumnTransformer`)**:
  - Numerical features: `SimpleImputer(strategy="median")` + `StandardScaler()`
  - Categorical features: `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore")`

## 3. Model Training, Tuning, & Business Selection

Run the training pipeline:

```powershell
python -m churn_pipeline.train
```

Three classification families are tuned using 5-fold `StratifiedKFold` cross-validation optimizing `roc_auc` (while tracking `average_precision` / PR-AUC and `f1`):
- **Logistic Regression** (`GridSearchCV` over `C`, `class_weight`)
- **Random Forest** (`RandomizedSearchCV` over `n_estimators`, `max_depth`, `min_samples_leaf`, `class_weight`)
- **HistGradientBoosting** (`RandomizedSearchCV` over `learning_rate`, `max_iter`, `max_depth`, `min_samples_leaf`, `l2_regularization`)

**Business Impact Selection (`src/churn_pipeline/evaluate.py`)**:
- Default business assumptions (`BusinessAssumptions` in `config.py`):
  - Retained Customer LTV: `$1,200`
  - Retention Offer Success Rate: `35%`
  - Retention Incentive Cost per Flagged Customer: `$100`
- For each tuned model, out-of-fold CV probabilities on the training set determine the decision threshold (`0.10`–`0.90`) that maximizes **Net Business Value**:
  `Net Business Value = (TP * 0.35 * $1,200) - ((TP + FP) * $100)`
- The winning pipeline and threshold are exported to `artifacts/churn_model_bundle.joblib`, and full metrics are saved to `artifacts/evaluation_report.json`.

## 4. Run the FastAPI Service

Start the API server:

```powershell
uvicorn churn_pipeline.api:app --host 0.0.0.0 --port 8000
```

Interactive OpenAPI documentation is available at:
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

### Example Prediction Request

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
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
    "TotalCharges": 269.55
  }'
```

### Example Response (Illustrative)

```json
{
  "customer_id": "7590-VHVEG",
  "churn_probability": 0.7421,
  "churn_prediction": 1,
  "churn_label": "Yes",
  "risk_tier": "High",
  "threshold_used": 0.38,
  "model_name": "logistic_regression"
}
```

## 5. Run Tests

```powershell
pytest -v
```
