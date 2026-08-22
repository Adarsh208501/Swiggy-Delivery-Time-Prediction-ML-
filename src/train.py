"""
src/train.py
------------
End-to-end training script for the Swiggy Delivery Time Prediction project.

Usage (from the project root):
    python src/train.py

What this script does
~~~~~~~~~~~~~~~~~~~~~
1.  Loads swiggy_cleaned.csv  (produced by data_clean_utils.py — unchanged)
2.  Applies the same column drops used in model_building.ipynb
3.  Performs the same 80/20 train/test split  (random_state=42)
4.  Applies PowerTransformer to the target column  (same as the notebook)
5.  Trains five models through the identical shared preprocessing pipeline:
      - Linear Regression   (existing baseline — preserved)
      - Random Forest        (existing best model — preserved)
      - XGBoost              (added previously)
      - LightGBM             (added previously)
      - MLP Neural Network   (new — sklearn MLPRegressor, no extra dependencies)
6.  Evaluates all models with MAE, RMSE and R² on train + test sets
7.  Prints a formatted comparison table
8.  Saves the best model (lowest test MAE) to:
      models/best_model.joblib
      models/model_info.json

MLP architecture (interview summary)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
  - 3 hidden layers: 128 → 64 → 32 neurons
  - Activation: ReLU (avoids vanishing gradients, standard for regression)
  - Optimiser: Adam (adaptive learning rate, works well out of the box)
  - Early stopping on a 10 % validation split (prevents overfitting without
    manual epoch tuning; restores the best weights automatically)
  - Inputs are already MinMax-scaled by the shared preprocessing pipeline,
    so the MLP receives normalised features in [0, 1] — which is exactly
    what neural networks need.
"""

import json
import os
import sys
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PowerTransformer

warnings.filterwarnings("ignore")

# Allow running from the project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.pipeline import (
    COLUMNS_TO_DROP,
    TARGET_COL,
    build_preprocessing_pipeline,
)

# ── Optional: XGBoost / LightGBM ─────────────────────────────────────────────

try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("[WARN] xgboost not installed — skipping XGBoost. Run: pip install xgboost")

try:
    from lightgbm import LGBMRegressor
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False
    print("[WARN] lightgbm not installed — skipping LightGBM. Run: pip install lightgbm")


# ── Paths ─────────────────────────────────────────────────────────────────────

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(ROOT_DIR, "swiggy_cleaned.csv")
MODELS_DIR = os.path.join(ROOT_DIR, "models")
MODEL_SAVE_PATH = os.path.join(MODELS_DIR, "best_model.joblib")
MODEL_INFO_PATH = os.path.join(MODELS_DIR, "model_info.json")
POWER_TRANSFORMER_PATH = os.path.join(MODELS_DIR, "power_transformer.joblib")


# ── Evaluation helper ─────────────────────────────────────────────────────────

def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Returns MAE, RMSE and R² for a set of predictions."""
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    return {"MAE": round(mae, 4), "RMSE": round(rmse, 4), "R2": round(r2, 4)}


# ── Print table ───────────────────────────────────────────────────────────────

def print_comparison_table(results: list[dict]) -> None:
    """Prints a formatted Markdown-style comparison table."""
    header = f"{'Model':<25} {'Train MAE':>10} {'Test MAE':>10} {'Train RMSE':>11} {'Test RMSE':>11} {'Train R²':>10} {'Test R²':>9}"
    sep = "-" * len(header)
    print("\n" + sep)
    print(header)
    print(sep)
    for r in results:
        print(
            f"{r['name']:<25}"
            f" {r['train']['MAE']:>10.4f}"
            f" {r['test']['MAE']:>10.4f}"
            f" {r['train']['RMSE']:>11.4f}"
            f" {r['test']['RMSE']:>11.4f}"
            f" {r['train']['R2']:>10.4f}"
            f" {r['test']['R2']:>9.4f}"
        )
    print(sep + "\n")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  Swiggy Delivery Time Prediction — Model Training")
    print("=" * 60)

    # ── 1. Load data ──────────────────────────────────────────────
    print(f"\n[1/5] Loading data from: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    print(f"      Loaded {len(df):,} rows × {len(df.columns)} columns")

    # ── 2. Drop columns not used for modelling (same as notebook) ─
    print("\n[2/5] Dropping non-feature columns...")
    df.drop(columns=COLUMNS_TO_DROP, inplace=True)
    print(f"      {len(df.columns)} columns remain")

    # ── 3. Split features / target, then train / test ─────────────
    print("\n[3/5] Splitting train / test  (80/20, random_state=42)...")
    X = df.drop(columns=TARGET_COL)
    y = df[TARGET_COL]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"      Train: {X_train.shape[0]:,} rows   Test: {X_test.shape[0]:,} rows")

    # ── 4. Target transformation (same PowerTransformer as notebook)
    print("\n[4/5] Applying PowerTransformer to target column...")
    pt = PowerTransformer()
    y_train_pt = np.asarray(pt.fit_transform(y_train.values.reshape(-1, 1))).ravel()

    # ── 5. Define models ──────────────────────────────────────────
    models = [
        ("Linear Regression", LinearRegression()),
        (
            "Random Forest",
            RandomForestRegressor(random_state=42, n_jobs=-1),
        ),
    ]

    if XGBOOST_AVAILABLE:
        models.append(
            (
                "XGBoost",
                XGBRegressor(
                    n_estimators=400,
                    learning_rate=0.05,
                    max_depth=6,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=42,
                    n_jobs=-1,
                    verbosity=0,
                ),
            )
        )

    if LIGHTGBM_AVAILABLE:
        models.append(
            (
                "LightGBM",
                LGBMRegressor(
                    n_estimators=400,
                    learning_rate=0.05,
                    num_leaves=63,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=42,
                    n_jobs=-1,
                    verbose=-1,
                ),
            )
        )

    # MLP Neural Network — always available (part of scikit-learn)
    # Architecture: 3 hidden layers (128 → 64 → 32), ReLU, Adam optimiser.
    # Early stopping monitors a 10 % validation split and restores the epoch
    # with the lowest validation loss, preventing overfitting automatically.
    # The inputs are already MinMax-scaled by the shared pipeline, so no
    # extra normalisation step is needed here.
    models.append(
        (
            "MLP Neural Network",
            MLPRegressor(
                hidden_layer_sizes=(128, 64, 32),  # 3 layers, narrowing funnel
                activation="relu",                  # standard non-linearity
                solver="adam",                      # adaptive optimiser
                learning_rate_init=0.001,           # Adam default
                max_iter=500,                       # upper bound on epochs
                early_stopping=True,               # stop when val loss stalls
                validation_fraction=0.1,            # 10 % of train for val
                n_iter_no_change=20,                # patience — 20 epochs
                random_state=42,
                verbose=False,
            ),
        )
    )

    # ── 6. Train, evaluate, collect results ───────────────────────
    print(f"\n[5/5] Training {len(models)} model(s)...")
    results = []
    trained_pipelines = {}

    for name, estimator in models:
        print(f"\n  → {name} ...")
        t0 = time.time()

        # Each model gets its own fresh preprocessing pipeline
        preprocessing = build_preprocessing_pipeline()
        model_pipeline = Pipeline(
            steps=[
                ("preprocessing", preprocessing),
                ("model", estimator),
            ]
        )

        model_pipeline.fit(X_train, y_train_pt)
        elapsed = time.time() - t0
        print(f"     Trained in {elapsed:.1f}s")

        # Predictions in transformed space → inverse → original minutes
        y_pred_train_pt = model_pipeline.predict(X_train)
        y_pred_test_pt = model_pipeline.predict(X_test)

        y_pred_train = np.asarray(pt.inverse_transform(
            y_pred_train_pt.reshape(-1, 1)
        )).ravel()
        y_pred_test = np.asarray(pt.inverse_transform(
            y_pred_test_pt.reshape(-1, 1)
        )).ravel()

        train_metrics = evaluate(y_train.values, y_pred_train)
        test_metrics = evaluate(y_test.values, y_pred_test)

        print(f"     Train → MAE={train_metrics['MAE']:.4f}  RMSE={train_metrics['RMSE']:.4f}  R²={train_metrics['R2']:.4f}")
        print(f"     Test  → MAE={test_metrics['MAE']:.4f}  RMSE={test_metrics['RMSE']:.4f}  R²={test_metrics['R2']:.4f}")

        results.append(
            {
                "name": name,
                "train": train_metrics,
                "test": test_metrics,
                "train_time_sec": round(elapsed, 2),
            }
        )
        trained_pipelines[name] = model_pipeline

    # ── 7. Comparison table ───────────────────────────────────────
    print_comparison_table(results)

    # ── 8. Pick best model by test MAE ───────────────────────────
    best = min(results, key=lambda r: r["test"]["MAE"])
    best_pipeline = trained_pipelines[best["name"]]
    print(f"🏆  Best model: {best['name']}  (Test MAE = {best['test']['MAE']:.4f} min)")

    # ── 9. Save model + metadata ──────────────────────────────────
    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(best_pipeline, MODEL_SAVE_PATH)
    print(f"\n✅  Model saved → {MODEL_SAVE_PATH}")

    # Save the full PowerTransformer so predict.py can do a correct inverse transform.
    # Storing only the lambda is insufficient — Yeo-Johnson inverse also needs
    # the internal StandardScaler that was fitted on the transformed training values.
    joblib.dump(pt, POWER_TRANSFORMER_PATH)
    print(f"✅  PowerTransformer saved → {POWER_TRANSFORMER_PATH}")

    model_info = {
        "best_model_name": best["name"],
        "feature_columns": list(X_train.columns),
        "target_column": TARGET_COL,
        "train_test_split": {"test_size": 0.2, "random_state": 42},
        # Keep lambda for backward-compat display; full PT is in power_transformer.joblib
        "power_transformer_lambda": float(pt.lambdas_[0]),
        "power_transformer_path": POWER_TRANSFORMER_PATH,
        "metrics": {
            "train": best["train"],
            "test": best["test"],
        },
        "all_model_results": results,
    }
    with open(MODEL_INFO_PATH, "w") as f:
        json.dump(model_info, f, indent=2)
    print(f"✅  Model info saved → {MODEL_INFO_PATH}")
    print("\nDone.")


if __name__ == "__main__":
    main()
