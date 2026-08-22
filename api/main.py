"""
api/main.py
-----------
FastAPI inference service for the Swiggy Delivery Time Prediction project.

Endpoints
~~~~~~~~~
  GET  /              — API info and links
  GET  /health        — model readiness check
  POST /predict       — single delivery time prediction

Design decisions
~~~~~~~~~~~~~~~~
  - Model loaded ONCE at startup via FastAPI's lifespan context manager,
    not on every request.  This keeps inference latency low and avoids
    repeated disk I/O.

  - Pydantic validation is handled automatically by FastAPI before the
    handler function is called.  422 Unprocessable Entity is returned for
    any schema violation, with field-level error details.

  - 503 Service Unavailable is returned if the model artifact is missing
    (i.e. train.py has not been run yet).

  - 500 Internal Server Error is returned for unexpected prediction failures,
    with the exception message surfaced so callers can diagnose issues.

  - The existing src/predict.py inference logic is reused unchanged.

Usage (from the project root, Anaconda Prompt):
  pip install fastapi "uvicorn[standard]"
  uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

Interactive docs auto-generated at:
  http://127.0.0.1:8000/docs   (Swagger UI)
  http://127.0.0.1:8000/redoc  (ReDoc)
"""

import os
import sys
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.responses import JSONResponse
import pandas as pd
from sklearn import set_config

# Ensure sklearn outputs pandas DataFrames for sequential ColumnTransformers
set_config(transform_output="pandas")

# ── project root on sys.path ──────────────────────────────────────────────────
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from src.predict import load_model, load_model_info, predict_delivery_time
from api.schemas import DeliveryRequest, ErrorResponse, HealthResponse, PredictionResponse

# SHAP explainability is optional — if the shap package is absent the /predict
# endpoint still works; it just returns top_features=[] instead of failing.
try:
    from src.explain import explain_single as _explain_single
    SHAP_AVAILABLE = True
except Exception:
    SHAP_AVAILABLE = False
    _explain_single = None


# ── Model state ───────────────────────────────────────────────────────────────
# Stored at module level so it is shared across all requests without reloading.

_model = None        # fitted sklearn Pipeline
_model_info = {}     # dict from models/model_info.json


# ── Lifespan: load once at startup, release at shutdown ───────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    FastAPI lifespan context manager.

    Everything before `yield` runs at startup; everything after runs at
    shutdown.  Loading the model here (rather than at module import time or
    per-request) keeps memory usage predictable and startup explicit.
    """
    global _model, _model_info

    model_path = os.path.join(ROOT_DIR, "models", "best_model.joblib")
    try:
        _model = load_model(model_path)
        _model_info = load_model_info()
        model_name = _model_info.get("best_model_name", "unknown")
        test_mae = _model_info.get("metrics", {}).get("test", {}).get("MAE", "N/A")
        print(f"✅  Model loaded: {model_name}  (Test MAE = {test_mae} min)")
    except FileNotFoundError as exc:
        print(f"⚠️   {exc}")
        print("    The /predict endpoint will return 503 until a model is trained.")

    yield  # application runs here

    # Shutdown: nothing to tear down for a joblib model
    _model = None
    _model_info = {}
    print("Model unloaded.")


# ── App ───────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Swiggy Delivery Time Prediction API",
    description=(
        "Predicts food delivery time (in minutes) from rider details, "
        "weather, traffic, and geolocation features.\n\n"
        "**Before calling `/predict`**, run `python src/train.py` from the "
        "project root to train and save the model artifact.\n\n"
        "All categorical fields accept only the values listed in the schema — "
        "see the `/predict` request body below for the full list."
    ),
    version="1.0.0",
    lifespan=lifespan,
    responses={
        status.HTTP_422_UNPROCESSABLE_ENTITY: {
            "description": "Validation Error — one or more input fields failed validation.",
        },
        status.HTTP_500_INTERNAL_SERVER_ERROR: {
            "model": ErrorResponse,
            "description": "Unexpected server error during prediction.",
        },
        status.HTTP_503_SERVICE_UNAVAILABLE: {
            "model": ErrorResponse,
            "description": "Model not loaded — run python src/train.py first.",
        },
    },
)


# ── Global exception handler ──────────────────────────────────────────────────

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """
    Catch-all for any unhandled exception.

    Returns a consistent JSON error envelope instead of leaking a raw Python
    traceback to the caller.
    """
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"status": "error", "detail": f"Internal server error: {str(exc)}"},
    )


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get(
    "/",
    summary="API root",
    tags=["Info"],
    include_in_schema=False,
)
def root():
    """Returns a brief API description and links."""
    return {
        "name": "Swiggy Delivery Time Prediction API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
        "predict": "/predict",
    }


@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    tags=["Info"],
)
def health():
    """
    Returns the current readiness status of the API.

    - **status**: `ok` when the model is loaded and predictions can be served;
      `degraded` when the model artifact is missing.
    - **model_name**: the winning model from the last training run.
    - **model_test_mae_minutes**: typical prediction error on held-out data.
    """
    test_metrics = _model_info.get("metrics", {}).get("test", {})
    return HealthResponse(
        status="ok" if _model is not None else "degraded",
        model_loaded=_model is not None,
        model_name=_model_info.get("best_model_name"),
        model_test_mae_minutes=test_metrics.get("MAE"),
        model_test_r2=test_metrics.get("R2"),
    )


@app.post(
    "/predict",
    response_model=PredictionResponse,
    summary="Predict delivery time",
    tags=["Prediction"],
    responses={
        status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ErrorResponse},
        status.HTTP_500_INTERNAL_SERVER_ERROR: {"model": ErrorResponse},
    },
)
def predict(request: DeliveryRequest):
    """
    Predict the delivery time for a single food order.

    **All fields are required.**  Categorical fields are validated against
    the allowed values listed in the schema — any unlisted value returns 422.

    Returns the estimated delivery time in minutes, the model name, and
    the model's test-set MAE (so callers know the typical error margin).

    ---
    **Example request** (copy-paste ready):
    ```json
    {
      "age": 29, "ratings": 4.7, "pickup_time_minutes": 8.0,
      "distance": 5.4, "traffic": "medium", "distance_type": "medium",
      "weather": "sunny", "type_of_order": "snack",
      "type_of_vehicle": "motorcycle", "festival": "no",
      "city_type": "urban", "city_name": "BANG",
      "order_month": 3, "order_day_of_week": "saturday",
      "is_weekend": 1, "order_time_of_day": "evening",
      "vehicle_condition": 2, "multiple_deliveries": 0.0
    }
    ```
    """
    # ── Guard: model must be loaded ───────────────────────────────
    if _model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "Model is not loaded. "
                "Run  python src/train.py  from the project root first, "
                "then restart the API server."
            ),
        )

    # ── Predict ───────────────────────────────────────────────────
    try:
        req_dict = request.model_dump()
        predicted_minutes = predict_delivery_time(_model, req_dict)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed: {exc}",
        )

    # ── SHAP explanation (best-effort — never blocks the prediction) ─────
    top_features = []
    if SHAP_AVAILABLE and _explain_single is not None:
        try:
            df_input = pd.DataFrame([req_dict])
            explanation = _explain_single(
                pipeline=_model,
                X_test=df_input,
                sample_index=0,
                top_n=10,
                save_path=os.path.join(ROOT_DIR, "models", "shap_api_temp.png"),
            )
            top_features = explanation.get("top_features", [])
        except Exception:
            # SHAP failure is non-fatal; return empty explanation list.
            top_features = []

    # ── Build response ────────────────────────────────────────────
    test_metrics = _model_info.get("metrics", {}).get("test", {})
    return PredictionResponse(
        predicted_delivery_time_minutes=round(float(predicted_minutes), 1),
        model_name=_model_info.get("best_model_name", "unknown"),
        model_test_mae_minutes=test_metrics.get("MAE"),
        top_features=top_features,
        status="success",
    )
