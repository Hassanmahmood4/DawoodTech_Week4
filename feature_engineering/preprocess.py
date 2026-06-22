"""
Feature engineering pipeline for Telco Customer Churn dataset.
Handles missing values, encoding, scaling, outlier treatment, and feature creation.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler

DATA_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = PROJECT_ROOT / "data" / "telco_churn_raw.csv"
PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "telco_churn_engineered.csv"


def load_raw_data(save: bool = True) -> pd.DataFrame:
    """Download or load the Telco Customer Churn dataset."""
    if RAW_DATA_PATH.exists():
        df = pd.read_csv(RAW_DATA_PATH)
    else:
        df = pd.read_csv(DATA_URL)
        if save:
            RAW_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(RAW_DATA_PATH, index=False)
    return df


def _clean_raw_data(df: pd.DataFrame) -> pd.DataFrame:
    """Initial cleaning: drop IDs, fix types, handle obvious missing values."""
    data = df.copy()

    if "customerID" in data.columns:
        data = data.drop(columns=["customerID"])

    # TotalCharges stored as object with blanks for new customers
    if "TotalCharges" in data.columns:
        data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")

    if "Churn" in data.columns:
        data["Churn"] = data["Churn"].map({"Yes": 1, "No": 0})

    return data


def _create_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer domain-specific features from existing columns."""
    data = df.copy()

    if {"tenure", "MonthlyCharges"}.issubset(data.columns):
        data["AvgMonthlySpend"] = data["MonthlyCharges"]
        data["TenureGroup"] = pd.cut(
            data["tenure"],
            bins=[-1, 12, 24, 48, 72],
            labels=["0-12", "13-24", "25-48", "49-72"],
        ).astype(str)

    if {"TotalCharges", "tenure"}.issubset(data.columns):
        data["ChargePerMonth"] = data["TotalCharges"] / (data["tenure"] + 1)

    if {"MonthlyCharges", "TotalCharges"}.issubset(data.columns):
        data["ChargeRatio"] = data["MonthlyCharges"] / (data["TotalCharges"] + 1)

    if {"OnlineSecurity", "OnlineBackup", "DeviceProtection"}.issubset(data.columns):
        security_cols = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
                         "TechSupport", "StreamingTV", "StreamingMovies"]
        existing = [c for c in security_cols if c in data.columns]
        data["NumAddOnServices"] = sum(
            (data[c] == "Yes").astype(int) for c in existing
        )

    if {"Contract", "PaperlessBilling"}.issubset(data.columns):
        data["IsMonthToMonth"] = (data["Contract"] == "Month-to-month").astype(int)

    return data


def _cap_outliers_iqr(series: pd.Series, factor: float = 1.5) -> pd.Series:
    """Cap numeric outliers using the IQR method."""
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - factor * iqr, q3 + factor * iqr
    return series.clip(lower=lower, upper=upper)


def engineer_features(df: pd.DataFrame, cap_outliers: bool = True) -> pd.DataFrame:
    """
    Full feature engineering workflow on raw/cleaned data.
    Returns a dataframe ready for modeling (with numeric target if present).
    """
    data = _clean_raw_data(df)
    data = _create_features(data)

    numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
    if "Churn" in numeric_cols:
        numeric_cols.remove("Churn")

    if cap_outliers:
        for col in numeric_cols:
            data[col] = _cap_outliers_iqr(data[col])

    return data


def save_engineered_dataset(df: pd.DataFrame, path: Path | None = None) -> Path:
    """Persist the feature-engineered dataset to CSV."""
    output = path or PROCESSED_DATA_PATH
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)
    return output


class FeatureEngineer:
    """
    Sklearn-compatible preprocessing pipeline for train/inference parity.
    Uses StandardScaler for numeric features and OneHotEncoder for categoricals.
    """

    def __init__(self, scaler: str = "standard"):
        self.scaler_type = scaler
        self.feature_names_: list[str] = []
        self.target_col_ = "Churn"
        self.pipeline_: Pipeline | None = None
        self.X_columns_: list[str] = []

    def _build_pipeline(self, X: pd.DataFrame) -> Pipeline:
        numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()

        scaler = StandardScaler() if self.scaler_type == "standard" else MinMaxScaler()

        numeric_transformer = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", scaler),
            ]
        )

        categorical_transformer = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )

        preprocessor = ColumnTransformer(
            transformers=[
                ("num", numeric_transformer, numeric_cols),
                ("cat", categorical_transformer, categorical_cols),
            ]
        )

        return Pipeline(steps=[("preprocessor", preprocessor)])

    def fit_transform(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray | None]:
        """Fit preprocessor and return transformed features (and target if present)."""
        data = engineer_features(df)
        y = None
        if self.target_col_ in data.columns:
            y = data[self.target_col_].values
            X = data.drop(columns=[self.target_col_])
        else:
            X = data

        self.X_columns_ = X.columns.tolist()
        self.pipeline_ = self._build_pipeline(X)
        X_transformed = self.pipeline_.fit_transform(X)

        preprocessor = self.pipeline_.named_steps["preprocessor"]
        self.feature_names_ = self._get_feature_names(preprocessor)

        return X_transformed, y

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Transform new data using the fitted pipeline."""
        if self.pipeline_ is None:
            raise RuntimeError("FeatureEngineer must be fitted before transform.")

        data = engineer_features(df)
        if self.target_col_ in data.columns:
            X = data.drop(columns=[self.target_col_])
        else:
            X = data

        X = X.reindex(columns=self.X_columns_, fill_value=0)
        return self.pipeline_.transform(X)

    @staticmethod
    def _get_feature_names(preprocessor: ColumnTransformer) -> list[str]:
        names: list[str] = []
        for name, transformer, columns in preprocessor.transformers_:
            if name == "remainder":
                continue
            if hasattr(transformer, "named_steps"):
                final_step = list(transformer.named_steps.values())[-1]
                if hasattr(final_step, "get_feature_names_out"):
                    cols = final_step.get_feature_names_out(columns)
                    names.extend(cols.tolist())
                else:
                    names.extend(columns)
            else:
                names.extend(columns)
        return names


if __name__ == "__main__":
    raw = load_raw_data()
    engineered = engineer_features(raw)
    path = save_engineered_dataset(engineered)
    print(f"Engineered dataset saved to {path}")
    print(f"Shape: {engineered.shape}")
    print(f"Churn rate: {engineered['Churn'].mean():.2%}")
