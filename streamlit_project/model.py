"""
model.py — Shared schema, validation, and cached inference helpers
for the Telecom Customer Churn Streamlit application.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

MODEL_PATH = Path(__file__).resolve().parent / "model.joblib"

RAW_FEATURE_ORDER = [
    "tenure",
    "monthly_charges",
    "total_charges",
    "support_tickets",
    "contract",
    "internet_service",
    "payment_method",
    "tech_support",
    "paperless_billing",
    "senior_citizen",
]

CONTRACT_OPTIONS = ["Month-to-month", "One year", "Two year"]
INTERNET_OPTIONS = ["Fiber optic", "DSL", "No"]
PAYMENT_OPTIONS = [
    "Electronic check",
    "Mailed check",
    "Bank transfer (automatic)",
    "Credit card (automatic)",
]
BINARY_OPTIONS = ["Yes", "No"]

DEFAULT_INPUTS: dict[str, Any] = {
    "tenure": 18,
    "monthly_charges": 74.5,
    "total_charges": 1341.0,
    "support_tickets": 2,
    "contract": "Month-to-month",
    "internet_service": "Fiber optic",
    "payment_method": "Electronic check",
    "tech_support": "No",
    "paperless_billing": "Yes",
    "senior_citizen": "No",
}


class ModelLoadError(Exception):
    """Raised when the saved Joblib artifact is missing or invalid."""


def load_model_artifact(path: Path = MODEL_PATH) -> dict[str, Any]:
    """Load and validate the trained Joblib bundle without exposing raw tracebacks."""
    if not path.exists():
        raise ModelLoadError(
            "Model file 'model.joblib' was not found. "
            "Please run `python train_model.py` to train and save the model first."
        )

    try:
        artifact = joblib.load(path)
    except Exception as exc:
        raise ModelLoadError(
            "The saved model file could not be read. Re-run `python train_model.py` to regenerate it."
        ) from exc

    if not isinstance(artifact, dict) or "pipeline" not in artifact or "metadata" not in artifact:
        raise ModelLoadError(
            "The loaded file does not match the expected model bundle format."
        )

    return artifact


def validate_inputs(values: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Return (errors, warnings) for a customer feature dictionary."""
    errors: list[str] = []
    warnings: list[str] = []

    missing = [col for col in RAW_FEATURE_ORDER if col not in values]
    if missing:
        errors.append(f"Missing required fields: {', '.join(missing)}")
        return errors, warnings

    if not (0 <= float(values["tenure"]) <= 72):
        errors.append("Tenure must be between 0 and 72 months.")
    if not (18.0 <= float(values["monthly_charges"]) <= 120.0):
        errors.append("Monthly charges must be between $18.00 and $120.00.")
    if not (0.0 <= float(values["total_charges"]) <= 10000.0):
        errors.append("Total charges must be between $0.00 and $10,000.00.")
    if not (0 <= int(values["support_tickets"]) <= 10):
        errors.append("Support tickets must be an integer between 0 and 10.")

    if values["contract"] not in CONTRACT_OPTIONS:
        errors.append("Select a valid contract type.")
    if values["internet_service"] not in INTERNET_OPTIONS:
        errors.append("Select a valid internet service option.")
    if values["payment_method"] not in PAYMENT_OPTIONS:
        errors.append("Select a valid payment method.")
    for field in ("tech_support", "paperless_billing", "senior_citizen"):
        if values[field] not in BINARY_OPTIONS:
            errors.append(f"Choose Yes or No for {field.replace('_', ' ')}.")

    expected_total = float(values["tenure"]) * float(values["monthly_charges"])
    if expected_total > 200 and abs(float(values["total_charges"]) - expected_total) / expected_total > 0.45:
        warnings.append(
            f"Total charges differ from tenure × monthly rate (~${expected_total:,.0f}). "
            "Proceed if reflecting historical discounts or plan changes."
        )

    return errors, warnings


def build_feature_dataframe(values: dict[str, Any]) -> pd.DataFrame:
    """Build a single-row DataFrame preserving the exact training column order."""
    ordered_row = {col: [values[col]] for col in RAW_FEATURE_ORDER}
    return pd.DataFrame(ordered_row, columns=RAW_FEATURE_ORDER)


def run_prediction(
    artifact: dict[str, Any],
    values: dict[str, Any],
    threshold: float = 0.50,
) -> dict[str, Any]:
    """Run prediction, probability lookup, and per-feature log-odds contributions."""
    pipeline = artifact["pipeline"]
    input_df = build_feature_dataframe(values)

    proba_supported = hasattr(pipeline, "predict_proba")
    if proba_supported:
        probabilities = pipeline.predict_proba(input_df)[0]
        retain_prob = float(probabilities[0])
        churn_prob = float(probabilities[1])
        predicted_class = int(churn_prob >= threshold)
    else:
        predicted_class = int(pipeline.predict(input_df)[0])
        churn_prob = float(predicted_class)
        retain_prob = 1.0 - churn_prob

    # Compute local linear contributions in standardized log-odds space
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]
    transformed = preprocessor.transform(input_df)[0]
    feature_names = list(preprocessor.get_feature_names_out())
    coefs = classifier.coef_[0]
    local_contribs = transformed * coefs

    contributions = sorted(
        [
            {
                "feature": name.replace("num__", "").replace("cat__", "").replace("_", " "),
                "contribution": round(float(val), 4),
                "direction": "Increases churn" if val >= 0 else "Reduces churn",
            }
            for name, val in zip(feature_names, local_contribs)
        ],
        key=lambda item: abs(item["contribution"]),
        reverse=True,
    )

    if churn_prob >= 0.65:
        risk_band = "High risk"
    elif churn_prob >= 0.35:
        risk_band = "Moderate watch"
    else:
        risk_band = "Low risk"

    return {
        "predicted_class": predicted_class,
        "label": "Likely to churn" if predicted_class == 1 else "Likely to stay",
        "risk_band": risk_band,
        "proba_supported": proba_supported,
        "churn_probability": churn_prob,
        "retain_probability": retain_prob,
        "log_odds": float(np.dot(transformed, coefs) + classifier.intercept_[0]),
        "contributions": contributions,
    }
