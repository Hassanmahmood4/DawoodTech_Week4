"""
End-to-end ML training pipeline:
- Multiple classifiers
- Model evaluation & comparison
- Hyperparameter tuning (GridSearchCV / RandomizedSearchCV)
- K-Fold cross-validation
- Model persistence with joblib
"""

from __future__ import annotations

import json
import warnings
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    RandomizedSearchCV,
    cross_val_score,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from feature_engineering.preprocess import (
    FeatureEngineer,
    engineer_features,
    load_raw_data,
    save_engineered_dataset,
)

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_PATH = PROJECT_ROOT / "models" / "comparison_results.json"


def get_models() -> dict:
    """Return baseline model instances."""
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "SVM": SVC(probability=True, random_state=42),
    }


def evaluate_model(y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray | None = None) -> dict:
    """Compute classification metrics."""
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }
    if y_proba is not None:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_proba))
    return metrics


def run_kfold_cv(model, X: np.ndarray, y: np.ndarray, n_splits: int = 5) -> dict:
    """K-Fold cross-validation for model stability assessment."""
    kfold = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    scores = cross_val_score(model, X, y, cv=kfold, scoring="f1")
    return {
        "cv_folds": n_splits,
        "cv_f1_mean": float(scores.mean()),
        "cv_f1_std": float(scores.std()),
        "cv_f1_scores": scores.tolist(),
    }


def tune_best_model(
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
) -> tuple[object, dict]:
    """Hyperparameter tuning using GridSearchCV or RandomizedSearchCV."""
    if model_name == "Random Forest":
        param_grid = {
            "n_estimators": [100, 200, 300],
            "max_depth": [5, 10, 15, None],
            "min_samples_split": [2, 5, 10],
        }
        base = RandomForestClassifier(random_state=42)
        search = GridSearchCV(base, param_grid, cv=5, scoring="f1", n_jobs=-1)
    elif model_name == "Decision Tree":
        param_grid = {
            "max_depth": [3, 5, 10, 15, None],
            "min_samples_split": [2, 5, 10, 20],
            "min_samples_leaf": [1, 2, 4],
        }
        base = DecisionTreeClassifier(random_state=42)
        search = GridSearchCV(base, param_grid, cv=5, scoring="f1", n_jobs=-1)
    elif model_name == "Logistic Regression":
        param_dist = {
            "C": [0.01, 0.1, 1, 10, 100],
            "penalty": ["l1", "l2"],
            "solver": ["liblinear", "saga"],
        }
        base = LogisticRegression(max_iter=2000, random_state=42)
        search = RandomizedSearchCV(
            base, param_dist, n_iter=15, cv=5, scoring="f1", random_state=42, n_jobs=-1
        )
    elif model_name == "SVM":
        param_grid = {
            "C": [0.1, 1, 10],
            "kernel": ["rbf", "linear"],
            "gamma": ["scale", "auto"],
        }
        base = SVC(probability=True, random_state=42)
        search = GridSearchCV(base, param_grid, cv=3, scoring="f1", n_jobs=-1)
    elif model_name == "KNN":
        param_grid = {"n_neighbors": [3, 5, 7, 9, 11], "weights": ["uniform", "distance"]}
        base = KNeighborsClassifier()
        search = GridSearchCV(base, param_grid, cv=5, scoring="f1", n_jobs=-1)
    else:
        raise ValueError(f"No tuning config for {model_name}")

    search.fit(X_train, y_train)
    return search.best_estimator_, {
        "best_params": search.best_params_,
        "best_cv_score": float(search.best_score_),
    }


def train_and_compare(test_size: float = 0.2, random_state: int = 42) -> dict:
    """Full training workflow: feature engineering, model comparison, tuning."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    raw_df = load_raw_data()
    engineered_df = save_engineered_dataset(engineer_features(raw_df))

    fe = FeatureEngineer(scaler="standard")
    X, y = fe.fit_transform(raw_df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    joblib.dump(fe, MODELS_DIR / "feature_engineer.joblib")

    comparison: dict = {
        "dataset": "Telco Customer Churn",
        "timestamp": datetime.now().isoformat(),
        "train_size": int(len(y_train)),
        "test_size": int(len(y_test)),
        "feature_count": int(X.shape[1]),
        "models": {},
    }

    best_name = ""
    best_f1 = -1.0
    best_model = None

    for name, model in get_models().items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None

        metrics = evaluate_model(y_test, y_pred, y_proba)
        cv_results = run_kfold_cv(model, X_train, y_train)

        model_path = MODELS_DIR / f"{name.lower().replace(' ', '_')}.joblib"
        joblib.dump(model, model_path)

        comparison["models"][name] = {
            **metrics,
            **cv_results,
            "classification_report": classification_report(y_test, y_pred, output_dict=True),
            "model_path": str(model_path),
        }

        if metrics["f1_score"] > best_f1:
            best_f1 = metrics["f1_score"]
            best_name = name
            best_model = model

    comparison["best_model"] = best_name
    comparison["best_f1"] = best_f1

    print(f"\nBest baseline model: {best_name} (F1={best_f1:.4f})")
    print("Tuning hyperparameters...")

    tuned_model, tune_info = tune_best_model(best_name, X_train, y_train)
    y_pred_tuned = tuned_model.predict(X_test)
    y_proba_tuned = tuned_model.predict_proba(X_test)[:, 1]

    tuned_metrics = evaluate_model(y_test, y_pred_tuned, y_proba_tuned)
    tuned_cv = run_kfold_cv(tuned_model, X_train, y_train)

    tuned_path = MODELS_DIR / "best_tuned_model.joblib"
    joblib.dump(tuned_model, tuned_path)

    comparison["tuned_model"] = {
        "base_model": best_name,
        **tuned_metrics,
        **tuned_cv,
        **tune_info,
        "classification_report": classification_report(y_test, y_pred_tuned, output_dict=True),
        "model_path": str(tuned_path),
    }

    # Save ROC curve data for Streamlit
    fpr, tpr, _ = roc_curve(y_test, y_proba_tuned)
    comparison["roc_curve"] = {"fpr": fpr.tolist(), "tpr": tpr.tolist()}

    with open(RESULTS_PATH, "w") as f:
        json.dump(comparison, f, indent=2)

    joblib.dump(
        {
            "X_test": X_test,
            "y_test": y_test,
            "feature_names": fe.feature_names_,
            "X_columns": fe.X_columns_,
        },
        MODELS_DIR / "test_data.joblib",
    )

    print(f"Tuned model F1: {tuned_metrics['f1_score']:.4f}")
    print(f"Results saved to {RESULTS_PATH}")

    return comparison


if __name__ == "__main__":
    results = train_and_compare()
    print("\n=== Model Comparison Summary ===")
    for name, metrics in results["models"].items():
        print(
            f"{name:22s} | Acc: {metrics['accuracy']:.4f} | "
            f"F1: {metrics['f1_score']:.4f} | AUC: {metrics.get('roc_auc', 0):.4f}"
        )
