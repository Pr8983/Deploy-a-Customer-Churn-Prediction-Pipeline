"""Central configuration, schema constants, and business impact parameters."""

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_DATA_PATH = DATA_DIR / "telco_churn.csv"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODEL_BUNDLE_PATH = ARTIFACTS_DIR / "churn_model_bundle.joblib"
EVALUATION_REPORT_PATH = ARTIFACTS_DIR / "evaluation_report.json"

TELCO_DATASET_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)

ID_COLUMN = "customerID"
TARGET_COLUMN = "Churn"

RAW_NUMERIC_COLUMNS = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
]

RAW_CATEGORICAL_COLUMNS = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

SERVICE_COLUMNS = [
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

ENGINEERED_NUMERIC_COLUMNS = [
    "avg_monthly_spend",
    "charge_ratio",
    "num_active_services",
    "is_auto_pay",
    "has_support_bundle",
]

ENGINEERED_CATEGORICAL_COLUMNS = [
    "tenure_group",
]

ALL_NUMERIC_COLUMNS = RAW_NUMERIC_COLUMNS + ENGINEERED_NUMERIC_COLUMNS
ALL_CATEGORICAL_COLUMNS = RAW_CATEGORICAL_COLUMNS + ENGINEERED_CATEGORICAL_COLUMNS


@dataclass(frozen=True)
class BusinessAssumptions:
    """Financial assumptions for retention-campaign business impact evaluation.

    Attributes:
        customer_ltv: Expected retained customer lifetime value ($) when saved.
        retention_success_rate: Probability a targeted true churner stays.
        incentive_cost: Cost ($) of retention offer/outreach per flagged customer.
    """

    customer_ltv: float = 1200.0
    retention_success_rate: float = 0.35
    incentive_cost: float = 100.0

    @property
    def tp_net_value(self) -> float:
        """Net expected dollar gain from intervening on a true churner."""
        return (self.retention_success_rate * self.customer_ltv) - self.incentive_cost

    @property
    def fp_net_value(self) -> float:
        """Net dollar impact from sending an incentive to a non-churner."""
        return -self.incentive_cost


DEFAULT_BUSINESS_ASSUMPTIONS = BusinessAssumptions()
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
