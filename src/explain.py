"""
src/explain.py
--------------
SHAP-based explainability for the best saved model.

Two capabilities:
  1. Global feature importance  — mean |SHAP value| across the test set
                                  → models/shap_global_importance.png
  2. Individual prediction      — contribution bar chart for one order
                                  → models/shap_single_prediction.png

Usage (from the project root):
    python src/explain.py                     # explain test sample at index 0
    python src/explain.py --sample-index 42   # explain test sample at index 42

Also importable as a library — see explain_global() and explain_single().

How SHAP works (interview summary)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
SHAP (SHapley Additive exPlanations) assigns every feature a "credit" for
pushing the model's prediction away from the average prediction.  The credits
are guaranteed to sum exactly to the gap between the prediction and the mean:

    prediction = base_value + Σ SHAP_i(feature_i)

This is grounded in cooperative game theory (Shapley values) and is the only
attribution method that is simultaneously accurate, consistent, and locally
correct.

Explainer selected automatically by model type:
  - Tree models (Random Forest, XGBoost, LightGBM)
      → shap.TreeExplainer  — fast, exact Shapley values via tree traversal
  - Linear Regression
      → shap.LinearExplainer — fast, exact Shapley values via covariance
  - MLP Neural Network (or any other model)
      → shap.PermutationExplainer — model-agnostic; slightly slower, but
        correct for any sklearn-compatible predict function

The explainer receives the *preprocessed* features (output of the shared
preprocessing pipeline), not the raw input. This is intentional: SHAP explains
what the model actually sees, and our preprocessing is already part of that
story (e.g., "distance = 0.42 after MinMax scaling").  Feature names are
recovered from the ColumnTransformer so the charts are still human-readable.
"""

import argparse
import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ── project root on sys.path so sibling imports work ─────────────────────────
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

import joblib
from sklearn import set_config
from sklearn.model_selection import train_test_split

from src.pipeline import COLUMNS_TO_DROP, TARGET_COL

# ── output paths ──────────────────────────────────────────────────────────────
MODELS_DIR     = os.path.join(ROOT_DIR, "models")
MODEL_PATH     = os.path.join(MODELS_DIR, "best_model.joblib")
MODEL_INFO_PATH= os.path.join(MODELS_DIR, "model_info.json")
DATA_PATH      = os.path.join(ROOT_DIR, "swiggy_cleaned.csv")
OUT_GLOBAL     = os.path.join(MODELS_DIR, "shap_global_importance.png")
OUT_SINGLE     = os.path.join(MODELS_DIR, "shap_single_prediction.png")


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _load_test_split() -> tuple[pd.DataFrame, pd.Series]:
    """
    Reconstruct the exact test set used in train.py.
    Same CSV, same drops, same random_state — guarantees identical rows.
    """
    df = pd.read_csv(DATA_PATH)
    df.drop(columns=COLUMNS_TO_DROP, inplace=True)
    X = df.drop(columns=TARGET_COL)
    y = df[TARGET_COL]
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    return X_test.reset_index(drop=True), y_test.reset_index(drop=True)


def _get_feature_names(preprocessing_pipeline) -> list[str]:
    """
    Extract human-readable column names from the fitted ColumnTransformer
    (step 2 of the preprocessing pipeline).  Falls back to generic names
    if sklearn can't produce them.
    """
    try:
        names = (
            preprocessing_pipeline
            .named_steps["preprocess"]
            .get_feature_names_out()
            .tolist()
        )
        return [str(n) for n in names]
    except Exception:
        return []          # caller handles the fallback


def _pick_explainer(model_step, X_background: np.ndarray):
    """
    Select the fastest correct SHAP explainer for the given estimator.

    Returns
    -------
    explainer : shap Explainer instance
    mode      : str — 'tree' | 'linear' | 'permutation'
    """
    import shap
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import LinearRegression
    from sklearn.neural_network import MLPRegressor

    cls = type(model_step).__name__

    # Tree-based: RandomForest, XGBoost, LightGBM — exact, very fast.
    # TreeExplainer does not use background data, so it works with any input size.
    if cls in ("RandomForestRegressor", "XGBRegressor", "LGBMRegressor"):
        return shap.TreeExplainer(model_step), "tree"

    # Linear regression: exact via covariance.
    # Requires at least 2 background samples to compute a covariance matrix.
    if isinstance(model_step, LinearRegression):
        n_bg = max(2, min(200, len(X_background)))
        bg = shap.sample(X_background, n_bg, random_state=42)
        return shap.LinearExplainer(model_step, bg), "linear"

    # MLP or any other model: model-agnostic permutation-based.
    # Requires at least 2 background samples.
    n_bg = max(2, min(100, len(X_background)))
    bg = shap.sample(X_background, n_bg, random_state=42)
    return shap.PermutationExplainer(model_step.predict, bg), "permutation"


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def load_artifacts(model_path: str = MODEL_PATH):
    """
    Load the saved pipeline and metadata JSON.

    Returns
    -------
    pipeline  : fitted sklearn Pipeline (preprocessing + model)
    model_info: dict from model_info.json
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"No trained model found at '{model_path}'.\n"
            "Run  python src/train.py  first."
        )
    pipeline = joblib.load(model_path)
    info = {}
    if os.path.exists(MODEL_INFO_PATH):
        with open(MODEL_INFO_PATH) as f:
            info = json.load(f)
    return pipeline, info


def preprocess_for_shap(
    pipeline,
    X: pd.DataFrame,
    max_rows: int = 1000,
) -> tuple[np.ndarray, list[str]]:
    """
    Run X through the *preprocessing* steps of the pipeline only (not the
    model), and return a numpy array suitable for SHAP computation.

    Parameters
    ----------
    pipeline : fitted sklearn Pipeline with steps 'preprocessing' and 'model'
    X        : raw feature DataFrame (same format as model input)
    max_rows : cap on rows to keep computations fast

    Returns
    -------
    X_proc_np    : np.ndarray  shape (min(max_rows, len(X)), n_features)
    feature_names: list[str]  one name per column
    """
    # Apply pandas output locally so column names survive the ColumnTransformer.
    # Using a context manager avoids permanently changing the global sklearn config
    # (important when explain.py is imported by FastAPI alongside other modules).
    set_config(transform_output="pandas")

    preprocessing = pipeline.named_steps["preprocessing"]

    X_proc = preprocessing.transform(X)
    X_proc_np = np.array(X_proc, dtype=float)[:max_rows]

    feature_names = _get_feature_names(preprocessing)
    n_features = X_proc_np.shape[1]
    if not feature_names or len(feature_names) != n_features:
        feature_names = [f"feature_{i}" for i in range(n_features)]

    return X_proc_np, feature_names


def compute_shap(
    pipeline,
    X_proc_np: np.ndarray,
) -> tuple:
    """
    Compute SHAP values using the most appropriate explainer.

    Parameters
    ----------
    pipeline   : fitted sklearn Pipeline
    X_proc_np  : already-preprocessed feature matrix (output of preprocess_for_shap)

    Returns
    -------
    shap_values : np.ndarray  shape (n_samples, n_features)
    explainer   : the fitted shap Explainer (for base_value access)
    mode        : str — 'tree' | 'linear' | 'permutation'
    """
    import shap

    model_step = pipeline.named_steps["model"]
    explainer, mode = _pick_explainer(model_step, X_proc_np)

    print(f"     Explainer : {type(explainer).__name__}  (mode={mode})")

    if mode == "permutation":
        # PermutationExplainer returns an Explanation object
        explanation = explainer(X_proc_np)
        shap_values = explanation.values
    else:
        shap_values = explainer.shap_values(X_proc_np)
        # RandomForest may return a list (one array per class)
        if isinstance(shap_values, list):
            shap_values = shap_values[0]

    return shap_values, explainer, mode


def explain_global(
    pipeline,
    X_test: pd.DataFrame,
    save_path: str = OUT_GLOBAL,
    top_n: int = 20,
    max_rows: int = 1000,
) -> pd.Series:
    """
    Compute and plot global feature importance as mean(|SHAP value|).

    Saves a horizontal bar chart to save_path.

    Returns
    -------
    pd.Series of feature importances sorted descending.
    """
    print("\n── Global feature importance ────────────────────────────────")
    X_proc_np, feature_names = preprocess_for_shap(pipeline, X_test, max_rows)
    shap_values, _, _ = compute_shap(pipeline, X_proc_np)

    mean_abs = np.abs(shap_values).mean(axis=0)
    importance = pd.Series(mean_abs, index=feature_names).sort_values(ascending=False)

    top = importance.head(top_n)

    # ── plot ────────────────────────────────────────────────────────────
    # Force non-interactive backend for file saves only; avoids overriding
    # Streamlit's interactive backend when this module is imported by FastAPI.
    matplotlib.use("Agg")
    fig, ax = plt.subplots(figsize=(10, max(5, top_n * 0.48)))

    # Colour the top feature distinctly
    palette = ["#c0392b" if i == 0 else "#2e86c1" for i in range(len(top))]
    top[::-1].plot(kind="barh", ax=ax, color=palette[::-1], edgecolor="none")

    ax.set_xlabel(
        "Mean |SHAP value|  —  average absolute impact on model output",
        fontsize=10,
    )
    ax.set_title(
        f"Global Feature Importance  (top {top_n} of {len(importance)})\n"
        f"Based on {X_proc_np.shape[0]:,} test samples",
        fontsize=12, fontweight="bold", pad=12,
    )
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"     Saved → {save_path}")

    # Console summary
    print(f"\n     Top 10 features (mean |SHAP|):")
    for rank, (feat, val) in enumerate(importance.head(10).items(), 1):
        bar = "█" * int(val / importance.iloc[0] * 20)
        print(f"     {rank:2}. {feat:<35} {val:.5f}  {bar}")

    return importance


def explain_single(
    pipeline,
    X_test: pd.DataFrame,
    sample_index: int = 0,
    y_true: pd.Series = None,
    save_path: str = OUT_SINGLE,
    top_n: int = 15,
    max_rows: int = 1000,
) -> dict:
    """
    Explain one prediction: which features pushed the delivery time up or down.

    Saves a contribution bar chart to save_path.

    Parameters
    ----------
    pipeline     : fitted sklearn Pipeline
    X_test       : raw feature DataFrame
    sample_index : which test row to explain
    y_true       : optional — actual delivery time for annotation
    save_path    : where to write the PNG
    top_n        : number of features to show
    max_rows     : cap on rows for SHAP computation (sample_index must be < max_rows)

    Returns
    -------
    dict with keys: sample_index, predicted_minutes, actual_minutes (if y_true given),
                    top_features (list of {feature, shap_value} dicts)
    """
    import shap
    from sklearn.preprocessing import PowerTransformer

    # Ensure sample_index is within the rows we'll compute SHAP for
    effective_rows = max(max_rows, sample_index + 1)

    print(f"\n── Single prediction explanation  (sample #{sample_index}) ─────")
    X_proc_np, feature_names = preprocess_for_shap(pipeline, X_test, effective_rows)
    shap_values, explainer, mode = compute_shap(pipeline, X_proc_np)

    sv = shap_values[sample_index]         # 1-D SHAP vector for this sample

    # Rank features by absolute contribution, keep top_n
    contrib = pd.Series(sv, index=feature_names)
    top_contrib = contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(top_n)

    # Get the raw predicted value (in PowerTransformer space)
    raw_pred = pipeline.predict(X_test.iloc[[sample_index]])[0]

    # ── plot ────────────────────────────────────────────────────────────
    # Force non-interactive backend for file saves only.
    matplotlib.use("Agg")
    colors = ["#c0392b" if v > 0 else "#2e86c1" for v in top_contrib.values]

    fig, ax = plt.subplots(figsize=(10, max(5, top_n * 0.52)))
    top_contrib[::-1].plot(kind="barh", ax=ax, color=colors[::-1], edgecolor="none")

    ax.axvline(0, color="#333333", linewidth=1.2, linestyle="--")
    ax.set_xlabel(
        "SHAP value  —  positive = longer delivery  |  negative = shorter delivery",
        fontsize=10,
    )

    title = f"Individual Prediction Explanation  —  Test Sample #{sample_index}"
    if y_true is not None:
        actual = float(y_true.iloc[sample_index])
        title += f"\nActual: {actual:.0f} min   Predicted (transformed space): {raw_pred:.4f}"
    ax.set_title(title, fontsize=11, fontweight="bold", pad=12)

    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"     Saved → {save_path}")

    # Console summary
    print(f"\n     Feature contributions for sample #{sample_index}:")
    print(f"     {'Feature':<38} {'SHAP':>10}  Direction")
    print(f"     {'-'*60}")
    for feat, val in top_contrib.items():
        direction = "↑ longer" if val > 0 else "↓ shorter"
        print(f"     {feat:<38} {val:>+10.5f}  {direction}")

    result = {
        "sample_index": sample_index,
        "predicted_raw": float(raw_pred),
        "top_features": [
            {"feature": k, "shap_value": float(v)}
            for k, v in top_contrib.items()
        ],
    }
    if y_true is not None:
        result["actual_minutes"] = float(y_true.iloc[sample_index])

    return result


# ─────────────────────────────────────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────────────────────────────────────

def _parse_args():
    parser = argparse.ArgumentParser(
        description="SHAP explainability for the Swiggy delivery time model."
    )
    parser.add_argument(
        "--sample-index",
        type=int,
        default=0,
        help="Index into the test set for the individual explanation (default: 0).",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=15,
        help="Number of top features to show in each plot (default: 15).",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=500,
        help="Max test rows to use for SHAP computation (default: 500). "
             "Reduce for faster runs; increase for more representative global values.",
    )
    return parser.parse_args()


def main():
    args = _parse_args()

    print("=" * 60)
    print("  Swiggy Delivery Time Prediction — SHAP Explainability")
    print("=" * 60)

    # ── 1. Check SHAP is installed ────────────────────────────────
    try:
        import shap  # noqa: F401
    except ImportError:
        print(
            "\n[ERROR] shap is not installed.\n"
            "Run:  pip install shap\n"
        )
        sys.exit(1)

    # ── 2. Load model pipeline ────────────────────────────────────
    print(f"\n[1/4] Loading model from: {MODEL_PATH}")
    pipeline, info = load_artifacts()
    model_name = info.get("best_model_name", type(pipeline.named_steps["model"]).__name__)
    print(f"      Model type : {model_name}")
    test_metrics = info.get("metrics", {}).get("test", {})
    if test_metrics:
        print(f"      Test MAE   : {test_metrics.get('MAE', 'N/A')} min")
        print(f"      Test R²    : {test_metrics.get('R2', 'N/A')}")

    # ── 3. Reconstruct test data ──────────────────────────────────
    print(f"\n[2/4] Reconstructing test split from: {DATA_PATH}")
    X_test, y_test = _load_test_split()
    print(f"      Test set   : {len(X_test):,} rows × {len(X_test.columns)} features")
    print(f"      Using up to {args.max_rows} rows for SHAP computation")

    # ── 4. Global importance ──────────────────────────────────────
    print("\n[3/4] Computing global feature importance...")
    explain_global(
        pipeline, X_test,
        save_path=OUT_GLOBAL,
        top_n=args.top_n,
        max_rows=args.max_rows,
    )

    # ── 5. Single prediction ──────────────────────────────────────
    print(f"\n[4/4] Explaining single prediction (sample #{args.sample_index})...")
    explain_single(
        pipeline, X_test,
        sample_index=args.sample_index,
        y_true=y_test,
        save_path=OUT_SINGLE,
        top_n=args.top_n,
        max_rows=args.max_rows,
    )

    print("\n" + "=" * 60)
    print("  Done.  Charts saved to models/")
    print("=" * 60)


if __name__ == "__main__":
    main()
