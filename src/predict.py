"""
src/predict.py
--------------
Inference module for the Swiggy Delivery Time Prediction project.

Usage — command-line demo:
    python src/predict.py

Usage — as a library:
    from src.predict import load_model, predict_delivery_time

    model = load_model()
    minutes = predict_delivery_time(model, {
        "age": 29,
        "ratings": 4.7,
        "weather": "sunny",
        "traffic": "medium",
        "vehicle_condition": 2,
        "type_of_order": "snack",
        "type_of_vehicle": "motorcycle",
        "multiple_deliveries": 0,
        "festival": "no",
        "city_type": "urban",
        "city_name": "BANG",
        "order_month": 3,
        "order_day_of_week": "saturday",
        "is_weekend": 1,
        "pickup_time_minutes": 8.0,
        "order_time_of_day": "evening",
        "distance": 5.4,
        "distance_type": "medium",
    })
    print(f"Estimated delivery time: {minutes:.1f} minutes")
"""

import json
import os
import sys
import warnings
from typing import Union

import joblib
import numpy as np
import pandas as pd
from sklearn import set_config

# Ensure sklearn outputs pandas DataFrames for sequential ColumnTransformers
set_config(transform_output="pandas")

warnings.filterwarnings("ignore")

# Allow running from the project root or src/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.pipeline import NUM_COLS, NOMINAL_CAT_COLS, ORDINAL_CAT_COLS, REMAINDER_COLS

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(ROOT_DIR, "models", "best_model.joblib")
MODEL_INFO_PATH = os.path.join(ROOT_DIR, "models", "model_info.json")
POWER_TRANSFORMER_PATH = os.path.join(ROOT_DIR, "models", "power_transformer.joblib")

# All 18 feature columns the model expects — matches X_train columns in train.py.
# NUM_COLS + NOMINAL_CAT_COLS + ORDINAL_CAT_COLS go through explicit transformers;
# REMAINDER_COLS (vehicle_condition, multiple_deliveries) pass through unchanged.
ALL_FEATURE_COLS = NUM_COLS + NOMINAL_CAT_COLS + ORDINAL_CAT_COLS + REMAINDER_COLS


def load_model(path: str = MODEL_PATH):
    """Load the saved best-model pipeline from disk."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"No trained model found at '{path}'.\n"
            "Run  python src/train.py  first to train and save a model."
        )
    model = joblib.load(path)
    # Force the loaded pipeline to output pandas DataFrames for intermediate steps.
    # This guarantees compatibility even if the model was originally trained/saved
    # when transform_output was configured for numpy (the default).
    if hasattr(model, "set_output"):
        model.set_output(transform="pandas")
    return model


def load_model_info(path: str = MODEL_INFO_PATH) -> dict:
    """Load the saved model metadata (metrics, feature list, etc.)."""
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


def predict_delivery_time(
    model,
    input_data: Union[dict, pd.DataFrame],
) -> float:
    """
    Predict delivery time in minutes for a single order or a batch.

    Parameters
    ----------
    model       : fitted sklearn Pipeline (loaded via load_model())
    input_data  : dict with feature values for one order, or a DataFrame
                  with one or more rows.

    Returns
    -------
    float  (single order) or np.ndarray  (batch) — predicted minutes
    """
    if isinstance(input_data, dict):
        df_input = pd.DataFrame([input_data])
    else:
        df_input = input_data.copy()

    # Ensure all expected feature columns are present
    missing_cols = set(ALL_FEATURE_COLS) - set(df_input.columns)
    if missing_cols:
        raise ValueError(
            f"Input is missing required feature columns: {sorted(missing_cols)}\n"
            f"Expected columns: {ALL_FEATURE_COLS}"
        )

    # Keep only the expected columns in the correct order
    df_input = df_input[ALL_FEATURE_COLS]

    # The model pipeline's last step predicts in PowerTransformer space.
    # Load the full fitted PowerTransformer saved by train.py for a correct
    # inverse transform (Yeo-Johnson inverse needs both lambdas_ AND _scaler).
    y_pred_pt = model.predict(df_input)

    if os.path.exists(POWER_TRANSFORMER_PATH):
        pt = joblib.load(POWER_TRANSFORMER_PATH)
        y_pred_original = np.asarray(pt.inverse_transform(
            y_pred_pt.reshape(-1, 1)
        )).ravel()
    else:
        # Fallback: use lambda from model_info.json (less accurate, for
        # backward-compat with artifacts produced before the fix).
        info = load_model_info()
        lmbda = info.get("power_transformer_lambda")
        if lmbda is not None:
            from sklearn.preprocessing import PowerTransformer as _PT
            pt_fallback = _PT()
            pt_fallback.lambdas_ = np.array([lmbda])
            y_pred_original = np.asarray(pt_fallback.inverse_transform(
                y_pred_pt.reshape(-1, 1)
            )).ravel()
        else:
            y_pred_original = y_pred_pt

    if isinstance(input_data, dict):
        return float(y_pred_original[0])
    return y_pred_original


# ── Demo ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 55)
    print("  Swiggy Delivery Time Prediction — Inference Demo")
    print("=" * 55)

    # Load model
    print(f"\nLoading model from: {MODEL_PATH}")
    model = load_model()

    # Load metadata
    info = load_model_info()
    if info:
        print(f"Model type    : {info.get('best_model_name', 'unknown')}")
        test_metrics = info.get("metrics", {}).get("test", {})
        print(f"Test MAE      : {test_metrics.get('MAE', 'N/A')} min")
        print(f"Test RMSE     : {test_metrics.get('RMSE', 'N/A')} min")
        print(f"Test R²       : {test_metrics.get('R2', 'N/A')}")

    # Sample predictions
    samples = [
        {
            "description": "Short urban daytime order",
            "features": {
                "age": 29.0,
                "ratings": 4.7,
                "pickup_time_minutes": 6.0,
                "distance": 2.5,
                "weather": "sunny",
                "type_of_order": "snack",
                "type_of_vehicle": "motorcycle",
                "festival": "no",
                "city_type": "urban",
                "city_name": "BANG",
                "order_month": 3,
                "order_day_of_week": "monday",
                "is_weekend": 0,
                "order_time_of_day": "afternoon",
                "traffic": "low",
                "distance_type": "short",
                "vehicle_condition": 2,
                "multiple_deliveries": 0.0,
            },
        },
        {
            "description": "Long semi-urban stormy Friday order",
            "features": {
                "age": 35.0,
                "ratings": 4.2,
                "pickup_time_minutes": 15.0,
                "distance": 18.0,
                "weather": "stormy",
                "type_of_order": "meal",
                "type_of_vehicle": "scooter",
                "festival": "no",
                "city_type": "semi-urban",
                "city_name": "INDO",
                "order_month": 5,
                "order_day_of_week": "friday",
                "is_weekend": 0,
                "order_time_of_day": "evening",
                "traffic": "jam",
                "distance_type": "long",
                "vehicle_condition": 1,
                "multiple_deliveries": 2.0,
            },
        },
        {
            "description": "Festival day metropolitan order",
            "features": {
                "age": 31.0,
                "ratings": 4.5,
                "pickup_time_minutes": 10.0,
                "distance": 7.0,
                "weather": "cloudy",
                "type_of_order": "drinks",
                "type_of_vehicle": "motorcycle",
                "festival": "yes",
                "city_type": "metropolitian",
                "city_name": "MUMB",
                "order_month": 10,
                "order_day_of_week": "saturday",
                "is_weekend": 1,
                "order_time_of_day": "night",
                "traffic": "high",
                "distance_type": "medium",
                "vehicle_condition": 3,
                "multiple_deliveries": 1.0,
            },
        },
    ]

    print("\n" + "─" * 55)
    for sample in samples:
        try:
            predicted = predict_delivery_time(model, sample["features"])
            print(f"\n📦  {sample['description']}")
            print(f"    Predicted delivery time: {predicted:.1f} minutes")
        except Exception as e:
            print(f"    ERROR: {e}")
    print("\n" + "─" * 55)


if __name__ == "__main__":
    main()
