"""
train_model.py — ChurnLens: Customer Retention Analytics
Generates a reproducible Telecom Customer Churn benchmark dataset,
trains a scikit-learn classification pipeline (StandardScaler + OneHotEncoder
+ L2 LogisticRegression), evaluates with stratified holdout & 5-fold CV,
and saves the full artifact bundle to model.joblib using Joblib.

Usage:
    python train_model.py
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_SEED = 42
TOTAL_SAMPLES = 2400
MODEL_PATH = Path(__file__).resolve().parent / "model.joblib"

NUMERIC_FEATURES = [
    "tenure",
    "monthly_charges",
    "total_charges",
    "support_tickets",
]

CATEGORICAL_FEATURES = [
    "contract",
    "internet_service",
    "payment_method",
    "tech_support",
    "paperless_billing",
    "senior_citizen",
]

RAW_FEATURE_ORDER = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def sigmoid(z: np.ndarray) -> np.ndarray:
    return np.where(
        z >= 0,
        1.0 / (1.0 + np.exp(-z)),
        np.exp(z) / (1.0 + np.exp(z)),
    )


def generate_dataset(n_samples: int = TOTAL_SAMPLES, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Create a deterministic synthetic telecom churn dataset with zero PII."""
    rng = np.random.default_rng(seed)

    contract = rng.choice(
        ["Month-to-month", "One year", "Two year"],
        size=n_samples,
        p=[0.54, 0.24, 0.22],
    )

    tenure_mean = np.where(contract == "Two year", 46, np.where(contract == "One year", 30, 15))
    tenure = np.clip(np.round(rng.normal(tenure_mean, 14)), 1, 72).astype(int)

    internet_service = rng.choice(
        ["Fiber optic", "DSL", "No"],
        size=n_samples,
        p=[0.44, 0.34, 0.22],
    )

    tech_support_prob = np.where(
        internet_service == "No",
        0.0,
        np.where(contract == "Two year", 0.56, 0.31),
    )
    tech_support = np.where(rng.random(n_samples) < tech_support_prob, "Yes", "No")

    senior_citizen = rng.choice(["No", "Yes"], size=n_samples, p=[0.82, 0.18])
    paperless_billing = rng.choice(["Yes", "No"], size=n_samples, p=[0.59, 0.41])
    payment_method = rng.choice(
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ],
        size=n_samples,
        p=[0.34, 0.21, 0.23, 0.22],
    )

    base_rate = np.where(
        internet_service == "Fiber optic",
        86.0,
        np.where(internet_service == "DSL", 56.0, 24.0),
    )
    support_fee = np.where(tech_support == "Yes", 8.0, 0.0)
    monthly_charges = np.round(
        np.clip(base_rate + support_fee + rng.normal(0, 9.5, size=n_samples), 18.0, 119.5),
        2,
    )

    billing_noise = rng.uniform(0.94, 1.06, size=n_samples)
    total_charges = np.round(np.maximum(0.0, tenure * monthly_charges * billing_noise), 2)

    ticket_lambda = (
        np.where(contract == "Month-to-month", 1.8, 0.9)
        + np.where(internet_service == "Fiber optic", 0.7, 0.2)
        + np.where(tech_support == "Yes", -0.45, 0.25)
    )
    support_tickets = np.clip(
        np.round(np.maximum(0.0, ticket_lambda + rng.normal(0, 1.35, size=n_samples))),
        0,
        10,
    ).astype(int)

    log_odds = (
        -1.25
        - 0.046 * (tenure - 24.0)
        + 0.022 * (monthly_charges - 62.0)
        + 0.44 * (support_tickets - 1.5)
        - 0.78 * (contract == "One year")
        - 1.68 * (contract == "Two year")
        + 0.68 * (internet_service == "Fiber optic")
        - 0.72 * (internet_service == "No")
        + 0.56 * (payment_method == "Electronic check")
        + 0.14 * (payment_method == "Mailed check")
        - 0.16 * (payment_method == "Credit card (automatic)")
        - 0.62 * (tech_support == "Yes")
        + 0.28 * (paperless_billing == "Yes")
        + 0.34 * (senior_citizen == "Yes")
        + rng.normal(0, 0.55, size=n_samples)
    )

    churn_prob = sigmoid(log_odds)
    churn = (rng.random(n_samples) < churn_prob).astype(int)

    df = pd.DataFrame(
        {
            "tenure": tenure,
            "monthly_charges": monthly_charges,
            "total_charges": total_charges,
            "support_tickets": support_tickets,
            "contract": contract,
            "internet_service": internet_service,
            "payment_method": payment_method,
            "tech_support": tech_support,
            "paperless_billing": paperless_billing,
            "senior_citizen": senior_citizen,
            "churn": churn,
        }
    )
    return df


def build_pipeline() -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(C=1.0, max_iter=1000, random_state=RANDOM_SEED)),
        ]
    )


def train_and_save(output_path: Path = MODEL_PATH) -> dict:
    df = generate_dataset(TOTAL_SAMPLES, RANDOM_SEED)
    X = df[RAW_FEATURE_ORDER].copy()
    y = df["churn"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_SEED, stratify=y
    )

    pipeline = build_pipeline()

    # 5-fold stratified cross-validation on training set
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    cv_acc = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="accuracy")
    cv_auc = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="roc_auc")

    # Fit final pipeline on full training split
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    fpr, tpr, thresholds = roc_curve(y_test, y_proba)

    # Feature importance from standardized coefficients
    feature_names = list(pipeline.named_steps["preprocessor"].get_feature_names_out())
    coefs = pipeline.named_steps["classifier"].coef_[0]
    importance_df = (
        pd.DataFrame(
            {
                "feature": feature_names,
                "coefficient": np.round(coefs, 4),
                "abs_coefficient": np.round(np.abs(coefs), 4),
            }
        )
        .sort_values("abs_coefficient", ascending=False)
        .to_dict(orient="records")
    )

    contract_rates = (
        df.groupby("contract")["churn"]
        .agg(total="count", churn_rate="mean")
        .reset_index()
        .to_dict(orient="records")
    )

    artifact = {
        "pipeline": pipeline,
        "metadata": {
            "model_name": "Telecom Customer Churn Classifier",
            "algorithm": "StandardScaler + OneHotEncoder + L2 LogisticRegression",
            "trained_at": date.today().isoformat(),
            "random_seed": RANDOM_SEED,
            "raw_feature_order": RAW_FEATURE_ORDER,
            "numeric_features": NUMERIC_FEATURES,
            "categorical_features": CATEGORICAL_FEATURES,
            "encoded_feature_names": feature_names,
            "dataset": {
                "name": "Synthetic Telecom Subscription Benchmark",
                "total_samples": int(len(df)),
                "train_samples": int(len(X_train)),
                "test_samples": int(len(X_test)),
                "churn_rate": round(float(y.mean()), 4),
            },
            "metrics": {
                "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
                "precision": round(float(precision_score(y_test, y_pred)), 4),
                "recall": round(float(recall_score(y_test, y_pred)), 4),
                "f1": round(float(f1_score(y_test, y_pred)), 4),
                "roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
                "log_loss": round(float(log_loss(y_test, y_proba)), 4),
                "cv_accuracy_mean": round(float(cv_acc.mean()), 4),
                "cv_accuracy_std": round(float(cv_acc.std()), 4),
                "cv_auc_mean": round(float(cv_auc.mean()), 4),
                "confusion_matrix": {
                    "tn": int(tn),
                    "fp": int(fp),
                    "fn": int(fn),
                    "tp": int(tp),
                },
            },
            "roc_curve": {
                "fpr": [round(float(x), 4) for x in fpr[:: max(1, len(fpr) // 50)]],
                "tpr": [round(float(x), 4) for x in tpr[:: max(1, len(tpr) // 50)]],
            },
            "feature_importance": importance_df,
            "contract_churn_rates": contract_rates,
        },
    }

    joblib.dump(artifact, output_path)
    print(f"Saved trained model artifact to: {output_path}")
    print("Test Metrics:", artifact["metadata"]["metrics"])
    return artifact


if __name__ == "__main__":
    train_and_save()
