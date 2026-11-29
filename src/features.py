
import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin


class ChurnFeatureEngineer(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        return self

    def transform(self, X):

        X = X.copy()

        # Convert TotalCharges to numeric
        X["TotalCharges"] = pd.to_numeric(
            X["TotalCharges"],
            errors="coerce"
        )

        # Create tenure groups
        X["tenure_group"] = pd.cut(
            X["tenure"],
            bins=[-1, 12, 24, 48, 72],
            labels=["New", "Short", "Medium", "Long"]
        )

        # Count subscribed services
        service_columns = [
            "PhoneService",
            "MultipleLines",
            "OnlineSecurity",
            "OnlineBackup",
            "DeviceProtection",
            "TechSupport",
            "StreamingTV",
            "StreamingMovies"
        ]

        X["service_count"] = (
            X[service_columns] == "Yes"
        ).sum(axis=1)

        # Calculate average monthly spend
        X["avg_monthly_spend"] = (
            X["TotalCharges"] /
            X["tenure"].replace(0, np.nan)
        )

        # Create family feature
        X["has_family"] = np.where(
            (X["Partner"] == "Yes") |
            (X["Dependents"] == "Yes"),
            "Yes",
            "No"
        )

        # Remove customer identifier
        X = X.drop(columns=["customerID"])

        return X
