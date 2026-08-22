"""
src/pipeline.py
---------------
Shared preprocessing pipeline for the Swiggy Delivery Time Prediction project.

This mirrors exactly the preprocessing strategy developed in model_building.ipynb:
  - MinMaxScaler on numerical columns
  - OneHotEncoder (drop="first") on nominal categoricals
  - OrdinalEncoder with domain-ordered categories on ordinal categoricals
  - SimpleImputer for categorical columns (mode or "missing" constant)
  - KNNImputer for remaining numerical NaN values

Centralising the pipeline here means every model — Linear Regression,
Random Forest, XGBoost, LightGBM — receives an identical feature matrix,
making comparisons fair.
"""

import sys
import os

# Allow importing data_clean_utils from the project root when this module
# is invoked from the src/ subdirectory.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
)
from sklearn import set_config

# Configure scikit-learn globally to output pandas DataFrames from all transformers.
# This is required because our multi-stage ColumnTransformer pipeline references columns
# by name in subsequent steps (e.g. preprocess scales NUM_COLS after imputation).
set_config(transform_output="pandas")

# ── Feature lists (identical to model_building.ipynb) ─────────────────────────

NUM_COLS = ["age", "ratings", "pickup_time_minutes", "distance"]

NOMINAL_CAT_COLS = [
    "weather",
    "type_of_order",
    "type_of_vehicle",
    "festival",
    "city_type",
    "city_name",
    "order_month",
    "order_day_of_week",
    "is_weekend",
    "order_time_of_day",
]

ORDINAL_CAT_COLS = ["traffic", "distance_type"]

# Columns that pass through the ColumnTransformer unchanged (remainder="passthrough").
# vehicle_condition is an integer-encoded ordinal (0=worst, 3=best).
# multiple_deliveries is imputed with mode in Step 1 then passed through Step 2.
REMAINDER_COLS = ["vehicle_condition", "multiple_deliveries"]

# Ordered categories for ordinal columns (from model_building.ipynb)
TRAFFIC_ORDER = ["low", "medium", "high", "jam"]
DISTANCE_TYPE_ORDER = ["short", "medium", "long", "very_long"]

# Columns dropped before modelling (from model_building.ipynb cell 8)
COLUMNS_TO_DROP = [
    "rider_id",
    "restaurant_latitude",
    "restaurant_longitude",
    "delivery_latitude",
    "delivery_longitude",
    "order_date",
    "order_time_hour",
    "order_day",
]

TARGET_COL = "time_taken"

# Columns filled with mode vs. "missing" constant (from model_building.ipynb)
FEATURES_TO_FILL_MODE = ["multiple_deliveries", "festival", "city_type"]
FEATURES_TO_FILL_MISSING = [
    col for col in NOMINAL_CAT_COLS if col not in FEATURES_TO_FILL_MODE
]


# ── Pipeline builder ──────────────────────────────────────────────────────────

def build_preprocessing_pipeline() -> Pipeline:
    """
    Returns the three-step sklearn preprocessing Pipeline:
      1. SimpleImputer  — fills categorical NaNs (mode or constant "missing")
      2. ColumnTransformer — scales numerics, OHE nominals, ordinal-encodes ordinals
      3. KNNImputer     — fills any remaining numerical NaNs via k-NN (k=5)

    The pipeline is compatible with any sklearn-API regressor appended as a
    final step.
    """

    # Step 1: categorical imputation
    simple_imputer = ColumnTransformer(
        transformers=[
            (
                "mode_imputer",
                SimpleImputer(strategy="most_frequent"),
                FEATURES_TO_FILL_MODE,
            ),
            (
                "missing_imputer",
                SimpleImputer(strategy="constant", fill_value="missing"),
                FEATURES_TO_FILL_MISSING,
            ),
        ],
        remainder="passthrough",
        n_jobs=-1,
        verbose_feature_names_out=False,
    )

    # Step 2: encoding + scaling
    preprocessor = ColumnTransformer(
        transformers=[
            ("scale", MinMaxScaler(), NUM_COLS),
            (
                "nominal_encode",
                OneHotEncoder(
                    drop="first",
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                NOMINAL_CAT_COLS,
            ),
            (
                "ordinal_encode",
                OrdinalEncoder(
                    categories=[TRAFFIC_ORDER, DISTANCE_TYPE_ORDER],
                    encoded_missing_value=-999,
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
                ORDINAL_CAT_COLS,
            ),
        ],
        remainder="passthrough",
        n_jobs=-1,
        verbose_feature_names_out=False,
    )

    # Step 3: KNN imputation for numerical NaNs that survive encoding
    knn_imputer = KNNImputer(n_neighbors=5)

    preprocessing_pipeline = Pipeline(
        steps=[
            ("simple_imputer", simple_imputer),
            ("preprocess", preprocessor),
            ("knn_imputer", knn_imputer),
        ]
    )

    return preprocessing_pipeline
