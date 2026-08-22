"""
api/schemas.py
--------------
Pydantic request and response models for the Swiggy Delivery Time Prediction API.

All categorical fields use Literal types so FastAPI surfaces valid choices
automatically in the auto-generated OpenAPI docs (/docs).

Fields correspond exactly to the 18 features the trained model expects
(= NUM_COLS + NOMINAL_CAT_COLS + ORDINAL_CAT_COLS + REMAINDER_COLS from
src/pipeline.py), mapped to human-readable names with field descriptions.
"""

from typing import Literal, Optional
from pydantic import BaseModel, Field


# ── Request ───────────────────────────────────────────────────────────────────

class DeliveryRequest(BaseModel):
    """Input features for a single delivery time prediction."""

    # ── Numerical features ────────────────────────────────────────
    age: float = Field(
        ...,
        ge=18, le=60,
        description="Rider age in years.",
        examples=[29],
    )
    ratings: float = Field(
        ...,
        ge=1.0, le=5.0,
        description="Rider's average customer rating (1.0–5.0).",
        examples=[4.7],
    )
    pickup_time_minutes: float = Field(
        ...,
        ge=0.0, le=120.0,
        description="Minutes elapsed from order placed to rider pickup.",
        examples=[8.0],
    )
    distance: float = Field(
        ...,
        ge=0.0, le=100.0,
        description="Haversine (straight-line) distance from restaurant to delivery location, in km.",
        examples=[5.4],
    )

    # ── Ordinal categorical features ──────────────────────────────
    traffic: Literal["low", "medium", "high", "jam"] = Field(
        ...,
        description="Road traffic density at order time.",
        examples=["medium"],
    )
    distance_type: Literal["short", "medium", "long", "very_long"] = Field(
        ...,
        description=(
            "Delivery distance category: "
            "short (<5 km), medium (5–10 km), long (10–15 km), very_long (≥15 km). "
            "Must be consistent with the 'distance' value."
        ),
        examples=["medium"],
    )

    # ── Nominal categorical features ──────────────────────────────
    weather: Literal["sunny", "cloudy", "fog", "windy", "stormy", "sandstorms"] = Field(
        ...,
        description="Weather condition at the time of the order.",
        examples=["sunny"],
    )
    type_of_order: Literal["snack", "meal", "drinks", "buffet"] = Field(
        ...,
        description="Category of food ordered.",
        examples=["snack"],
    )
    type_of_vehicle: Literal["motorcycle", "scooter", "electric_scooter", "bicycle"] = Field(
        ...,
        description="Rider's delivery vehicle.",
        examples=["motorcycle"],
    )
    festival: Literal["yes", "no"] = Field(
        ...,
        description="Whether the order was placed on a public festival day.",
        examples=["no"],
    )
    city_type: Literal["urban", "metropolitian", "semi-urban"] = Field(
        ...,
        description="City classification of the delivery area.",
        examples=["urban"],
    )
    city_name: str = Field(
        ...,
        min_length=2, max_length=10,
        description=(
            "Short city code extracted from the rider ID "
            "(e.g. BANG for Bangalore, INDO for Indore, MUMB for Mumbai)."
        ),
        examples=["BANG"],
    )
    order_month: int = Field(
        ...,
        ge=1, le=12,
        description="Month when the order was placed (1 = January, 12 = December).",
        examples=[3],
    )
    order_day_of_week: Literal[
        "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"
    ] = Field(
        ...,
        description="Day of the week when the order was placed (lowercase).",
        examples=["saturday"],
    )
    is_weekend: Literal[0, 1] = Field(
        ...,
        description="1 if order_day_of_week is Saturday or Sunday, else 0.",
        examples=[1],
    )
    order_time_of_day: Literal[
        "after_midnight", "morning", "afternoon", "evening", "night"
    ] = Field(
        ...,
        description=(
            "Time-of-day bucket when the order was placed: "
            "after_midnight (0–6h), morning (6–12h), afternoon (12–17h), "
            "evening (17–20h), night (20–24h)."
        ),
        examples=["evening"],
    )

    # ── Remainder / passthrough features ─────────────────────────
    vehicle_condition: Literal[0, 1, 2, 3] = Field(
        ...,
        description=(
            "Rider vehicle condition score (0 = worst, 3 = best). "
            "Passed through the pipeline unchanged."
        ),
        examples=[2],
    )
    multiple_deliveries: Literal[0.0, 1.0, 2.0, 3.0] = Field(
        ...,
        description="Number of simultaneous deliveries in this trip (0–3).",
        examples=[0.0],
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "age": 29,
                "ratings": 4.7,
                "pickup_time_minutes": 8.0,
                "distance": 5.4,
                "traffic": "medium",
                "distance_type": "medium",
                "weather": "sunny",
                "type_of_order": "snack",
                "type_of_vehicle": "motorcycle",
                "festival": "no",
                "city_type": "urban",
                "city_name": "BANG",
                "order_month": 3,
                "order_day_of_week": "saturday",
                "is_weekend": 1,
                "order_time_of_day": "evening",
                "vehicle_condition": 2,
                "multiple_deliveries": 0.0,
            }
        }
    }


# ── Responses ─────────────────────────────────────────────────────────────────

class ShapFeatureContribution(BaseModel):
    """A single feature's contribution to the prediction (SHAP value)."""
    feature: str = Field(..., description="Name of the feature.")
    shap_value: float = Field(..., description="Impact of the feature on the prediction. Positive increases time, negative decreases it.")


class PredictionResponse(BaseModel):
    """Successful prediction response."""

    predicted_delivery_time_minutes: float = Field(
        ...,
        description="Estimated delivery time in minutes (rounded to 1 decimal place).",
        examples=[27.4],
    )
    model_name: str = Field(
        ...,
        description="Name of the model that produced this prediction.",
        examples=["XGBoost"],
    )
    model_test_mae_minutes: Optional[float] = Field(
        None,
        description="Mean Absolute Error of the model on the held-out test set (in minutes). "
                    "Indicates the typical prediction error you can expect.",
        examples=[8.3],
    )
    top_features: Optional[list[ShapFeatureContribution]] = Field(
        None,
        description="Top features influencing this specific prediction (SHAP values).",
    )
    status: Literal["success"] = "success"


class HealthResponse(BaseModel):
    """Health check response."""

    status: Literal["ok", "degraded"] = Field(
        ...,
        description="'ok' if the model is loaded and ready; 'degraded' if model is not available.",
    )
    model_loaded: bool = Field(
        ...,
        description="True if the trained model artifact was successfully loaded at startup.",
    )
    model_name: Optional[str] = Field(
        None,
        description="Name of the loaded model (e.g. 'XGBoost', 'Random Forest').",
    )
    model_test_mae_minutes: Optional[float] = Field(
        None,
        description="Test-set MAE for the loaded model, in minutes.",
    )
    model_test_r2: Optional[float] = Field(
        None,
        description="Test-set R² for the loaded model.",
    )


class ErrorResponse(BaseModel):
    """Standard error response envelope."""
    status: Literal["error"] = "error"
    detail: str
