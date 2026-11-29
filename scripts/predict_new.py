
import argparse
import sys
from pathlib import Path

import joblib
import pandas as pd


# Find project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Add project root to Python path
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def predict_customers(input_file, output_file):

    # Load saved model
    model_path = PROJECT_ROOT / "models" / "xgboost_churn_model.joblib"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Saved model not found: {model_path}"
        )

    artifact = joblib.load(model_path)

    model = artifact["model"]
    threshold = artifact["threshold"]

    # Load new customer data
    input_path = Path(input_file)

    if not input_path.is_absolute():
        input_path = PROJECT_ROOT / input_path

    if not input_path.exists():
        raise FileNotFoundError(
            f"Input CSV not found: {input_path}"
        )

    customers = pd.read_csv(input_path)

    if customers.empty:
        raise ValueError("Input CSV contains no customer records.")

    # Remove target column if accidentally included
    if "Churn" in customers.columns:
        customers = customers.drop(columns=["Churn"])

    # Required input columns
    required_columns = [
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
        "TotalCharges"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in customers.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Keep required columns in the expected order
    X_new = customers[required_columns].copy()

    # Predict churn probabilities
    probabilities = model.predict_proba(X_new)[:, 1]

    # Apply selected business threshold
    predictions = (probabilities >= threshold).astype(int)

    # Prepare output
    results = pd.DataFrame({
        "customerID": customers["customerID"],
        "churn_probability": probabilities,
        "churn_prediction": [
            "Yes" if prediction == 1 else "No"
            for prediction in predictions
        ]
    })

    # Save predictions
    output_path = Path(output_file)

    if not output_path.is_absolute():
        output_path = PROJECT_ROOT / output_path

    output_path.parent.mkdir(parents=True, exist_ok=True)

    results.to_csv(output_path, index=False)

    print("\nCustomer churn predictions completed!")
    print("--------------------------------------")
    print("Customers processed:", len(results))
    print("Selected threshold:", round(threshold, 2))
    print("Predicted churn:", (predictions == 1).sum())
    print("Predicted not churn:", (predictions == 0).sum())
    print("Output saved to:", output_path)

    print("\nPrediction Results:")
    print(results.head(10).to_string(index=False))


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Predict customer churn from a CSV file."
    )

    parser.add_argument(
        "input_file",
        help="Path to the new customer CSV file"
    )

    parser.add_argument(
        "--output",
        default="outputs/predictions.csv",
        help="Path to save predictions"
    )

    args = parser.parse_args()

    predict_customers(
        args.input_file,
        args.output
    )
