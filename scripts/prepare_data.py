"""Prepare the Telco customer churn dataset (download online or generate offline).

Uses only Python's standard library so it can generate a realistic Telco-schema
dataset even in offline environments before installing ML dependencies.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import random
import urllib.request

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "raw" / "telco_churn.csv"
TELCO_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def generate_telco_sample_csv(
    output_path: Path = DEFAULT_OUTPUT,
    n_rows: int = 7043,
    seed: int = 42,
) -> Path:
    """Generate a realistic 7,043-row Telco-schema CSV with real-world imperfections."""
    rng = random.Random(seed)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "customerID",
        "gender",
        "SeniorCitizen",
        "Partner",
        "Dependents",
        "tenure",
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
        "MonthlyCharges",
        "TotalCharges",
        "Churn",
    ]

    contracts = ["Month-to-month", "One year", "Two year"]
    contract_weights = [0.55, 0.21, 0.24]
    internet_opts = ["Fiber optic", "DSL", "No"]
    internet_weights = [0.44, 0.34, 0.22]
    payment_opts = [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]
    payment_weights = [0.34, 0.23, 0.22, 0.21]

    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()

        for idx in range(n_rows):
            cust_id = f"{1000 + idx:04d}-{rng.choice('ABCDEFGHJKLMNPQRSTUVWXYZ')}{rng.randint(1000, 9999)}"
            gender = rng.choice(["Male", "Female"])
            senior = 1 if rng.random() < 0.16 else 0
            partner = "Yes" if rng.random() < 0.48 else "No"
            dependents = "Yes" if (partner == "Yes" and rng.random() < 0.48) or rng.random() < 0.12 else "No"

            contract = rng.choices(contracts, weights=contract_weights, k=1)[0]
            if contract == "Month-to-month":
                tenure = 0 if rng.random() < 0.003 else rng.randint(1, 36)
            elif contract == "One year":
                tenure = rng.randint(8, 60)
            else:
                tenure = rng.randint(24, 72)

            phone_service = "Yes" if rng.random() < 0.90 else "No"
            if phone_service == "No":
                multiple_lines = "No phone service"
            else:
                multiple_lines = "Yes" if rng.random() < 0.47 else "No"

            internet = rng.choices(internet_opts, weights=internet_weights, k=1)[0]
            if internet == "No":
                online_sec = online_bak = dev_prot = tech_sup = stream_tv = stream_mov = "No internet service"
            else:
                online_sec = "Yes" if rng.random() < 0.36 else "No"
                online_bak = "Yes" if rng.random() < 0.44 else "No"
                dev_prot = "Yes" if rng.random() < 0.44 else "No"
                tech_sup = "Yes" if rng.random() < 0.37 else "No"
                stream_tv = "Yes" if rng.random() < 0.49 else "No"
                stream_mov = "Yes" if rng.random() < 0.49 else "No"

            paperless = "Yes" if rng.random() < 0.59 else "No"
            payment = rng.choices(payment_opts, weights=payment_weights, k=1)[0]

            base_charge = 20.0 if phone_service == "Yes" else 0.0
            if multiple_lines == "Yes":
                base_charge += 8.0
            if internet == "DSL":
                base_charge += 25.0
            elif internet == "Fiber optic":
                base_charge += 50.0
            for addon in (online_sec, online_bak, dev_prot, tech_sup):
                if addon == "Yes":
                    base_charge += 6.0
            for stream in (stream_tv, stream_mov):
                if stream == "Yes":
                    base_charge += 10.0

            monthly_charges = round(max(18.25, base_charge + rng.gauss(0.0, 4.5)), 2)

            if tenure == 0:
                total_charges_str = " "  # Mirrors real-world Telco blank TotalCharges
            else:
                noise_factor = rng.uniform(0.95, 1.05)
                total_charges_str = f"{monthly_charges * tenure * noise_factor:.2f}"

            # Realistic log-odds churn model
            logit = -1.25
            logit += -0.042 * tenure
            if contract == "Month-to-month":
                logit += 1.25
            elif contract == "Two year":
                logit -= 1.35
            else:
                logit -= 0.45

            if internet == "Fiber optic":
                logit += 0.80
            elif internet == "No":
                logit -= 0.75

            if payment == "Electronic check":
                logit += 0.55
            elif "automatic" in payment:
                logit -= 0.30

            if online_sec == "Yes":
                logit -= 0.45
            if tech_sup == "Yes":
                logit -= 0.45
            if paperless == "Yes":
                logit += 0.25
            if senior == 1:
                logit += 0.30
            if dependents == "Yes":
                logit -= 0.25
            logit += 0.012 * (monthly_charges - 65.0)

            churn_prob = _sigmoid(logit)
            churn = "Yes" if rng.random() < churn_prob else "No"

            # Inject a small fraction of realistic missing values for cleaning tests
            if tenure > 0 and rng.random() < 0.004:
                total_charges_str = ""
            if rng.random() < 0.003:
                internet = ""
            if rng.random() < 0.003:
                monthly_charges_val = ""
            else:
                monthly_charges_val = f"{monthly_charges:.2f}"

            writer.writerow(
                {
                    "customerID": cust_id,
                    "gender": gender,
                    "SeniorCitizen": senior,
                    "Partner": partner,
                    "Dependents": dependents,
                    "tenure": tenure,
                    "PhoneService": phone_service,
                    "MultipleLines": multiple_lines,
                    "InternetService": internet,
                    "OnlineSecurity": online_sec,
                    "OnlineBackup": online_bak,
                    "DeviceProtection": dev_prot,
                    "TechSupport": tech_sup,
                    "StreamingTV": stream_tv,
                    "StreamingMovies": stream_mov,
                    "Contract": contract,
                    "PaperlessBilling": paperless,
                    "PaymentMethod": payment,
                    "MonthlyCharges": monthly_charges_val,
                    "TotalCharges": total_charges_str,
                    "Churn": churn,
                }
            )

    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Telco churn dataset.")
    parser.add_argument(
        "--download",
        action="store_true",
        help="Attempt to download the public IBM Telco Customer Churn dataset.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Destination CSV path.",
    )
    args = parser.parse_args()

    if args.download:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(TELCO_URL, timeout=30) as response:
            args.output.write_bytes(response.read())
        print(f"Downloaded dataset to {args.output}")
    else:
        generate_telco_sample_csv(args.output)
        print(f"Generated offline Telco-schema dataset at {args.output}")


if __name__ == "__main__":
    main()
