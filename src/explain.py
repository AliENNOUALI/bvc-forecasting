"""
explain.py — Model explainability for BVC direction & volatility models.

Uses SHAP to generate:
    • Beeswarm summary plot
    • Waterfall plot for a single prediction
    • Dependence plots for top-K features
    • Natural-language explanation of a prediction

Author:  Ali Ennouali
Created: 2025
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import shap

# ---------------------------------------------------------------------------
# Logger
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


# ===================================================================
# SHAP explainer factory
# ===================================================================

def get_shap_explainer(
    model: Any,
    X_background: pd.DataFrame,
    model_type: str = "tree",
) -> shap.Explainer:
    """Create an appropriate SHAP explainer for the given model.

    Parameters
    ----------
    model : Any
        Trained model (XGBoost, LightGBM, or sklearn-compatible).
    X_background : pd.DataFrame
        Background dataset for the explainer (typically a sample of training data).
    model_type : str
        ``"tree"`` for tree-based models, ``"kernel"`` for others.

    Returns
    -------
    shap.Explainer
    """
    if model_type == "tree":
        return shap.TreeExplainer(model)
    else:
        return shap.KernelExplainer(model.predict, shap.sample(X_background, 100))


def compute_shap_values(
    model: Any,
    X: pd.DataFrame,
    model_type: str = "tree",
    background: Optional[pd.DataFrame] = None,
) -> shap.Explanation:
    """Compute SHAP values for a dataset.

    Parameters
    ----------
    model : Any
        Trained model.
    X : pd.DataFrame
        Feature matrix to explain.
    model_type : str
        ``"tree"`` or ``"kernel"``.
    background : pd.DataFrame | None
        Background data (required for kernel explainer).

    Returns
    -------
    shap.Explanation
    """
    bg = background if background is not None else X
    explainer = get_shap_explainer(model, bg, model_type=model_type)
    shap_values = explainer(X)
    logger.info("SHAP values computed for %d samples, %d features.", X.shape[0], X.shape[1])
    return shap_values


# ===================================================================
# Plots
# ===================================================================

def plot_summary(
    shap_values: shap.Explanation,
    max_display: int = 20,
    plot_type: str = "dot",
) -> None:
    """Generate a SHAP beeswarm (summary) plot.

    Parameters
    ----------
    shap_values : shap.Explanation
    max_display : int
        Number of features to show.
    plot_type : str
        ``"dot"`` for beeswarm, ``"bar"`` for bar chart.
    """
    shap.summary_plot(shap_values, max_display=max_display, plot_type=plot_type, show=True)


def plot_waterfall(
    shap_values: shap.Explanation,
    index: int = 0,
    max_display: int = 15,
) -> None:
    """Generate a SHAP waterfall plot for a single prediction.

    Parameters
    ----------
    shap_values : shap.Explanation
    index : int
        Row index of the sample to explain.
    max_display : int
    """
    shap.waterfall_plot(shap_values[index], max_display=max_display, show=True)


def plot_dependence(
    shap_values: shap.Explanation,
    feature_names: Optional[List[str]] = None,
    top_k: int = 5,
) -> None:
    """Generate SHAP dependence plots for top-K features.

    Parameters
    ----------
    shap_values : shap.Explanation
    feature_names : list[str] | None
        If ``None``, the top-K features by mean |SHAP| are used.
    top_k : int
        Number of features to plot.
    """
    if feature_names is None:
        mean_abs = np.abs(shap_values.values).mean(axis=0)
        top_idx = np.argsort(mean_abs)[::-1][:top_k]
        if hasattr(shap_values, "feature_names") and shap_values.feature_names is not None:
            feature_names = [shap_values.feature_names[i] for i in top_idx]
        else:
            feature_names = [f"Feature {i}" for i in top_idx]

    for feat in feature_names:
        shap.dependence_plot(feat, shap_values.values, shap_values.data,
                             feature_names=shap_values.feature_names, show=True)


# ===================================================================
# Natural-language explanation
# ===================================================================

def explain_prediction(
    model: Any,
    X: pd.DataFrame,
    index: int,
    model_type: str = "tree",
    background: Optional[pd.DataFrame] = None,
    top_k: int = 5,
) -> str:
    """Return a human-readable explanation for a single prediction.

    Parameters
    ----------
    model : Any
        Trained classifier.
    X : pd.DataFrame
        Feature matrix.
    index : int
        Row index to explain.
    model_type : str
        ``"tree"`` or ``"kernel"``.
    background : pd.DataFrame | None
        Background data for kernel explainer.
    top_k : int
        Number of top contributing features to mention.

    Returns
    -------
    str
        Natural-language summary (e.g., ``"RSI crossed above 70 and
        ATR spiked, contributing positively to an upward direction signal."``).
    """
    sv = compute_shap_values(model, X, model_type=model_type, background=background)
    single = sv[index]

    # Sort features by |SHAP|
    abs_vals = np.abs(single.values)
    sorted_idx = np.argsort(abs_vals)[::-1][:top_k]

    feature_names = (
        single.feature_names
        if hasattr(single, "feature_names") and single.feature_names is not None
        else X.columns.tolist()
    )

    parts: List[str] = []
    for i in sorted_idx:
        fname = feature_names[i]
        fval = single.data[i]
        shap_val = single.values[i]
        direction = "positively" if shap_val > 0 else "negatively"
        parts.append(f"{fname}={fval:.4f} (SHAP {shap_val:+.4f}, contributing {direction})")

    # Overall prediction direction
    base_value = float(single.base_values) if hasattr(single, "base_values") else 0.5
    total_shap = float(single.values.sum())
    pred_direction = "UPWARD" if (base_value + total_shap) > 0.5 else "DOWNWARD"
    confidence = abs(base_value + total_shap - 0.5) * 2  # rough confidence proxy

    explanation = (
        f"Prediction: {pred_direction} (confidence ≈ {confidence:.1%}).\n"
        f"Top contributing features:\n"
    )
    for p in parts:
        explanation += f"  • {p}\n"

    logger.info("Explanation generated for index=%d", index)
    return explanation


# ===================================================================
# Volatility SHAP analysis
# ===================================================================

def explain_volatility_model(
    model: Any,
    X: pd.DataFrame,
    model_type: str = "tree",
    background: Optional[pd.DataFrame] = None,
    top_k: int = 10,
) -> shap.Explanation:
    """Compute and plot SHAP analysis for a volatility model.

    Generates a summary plot and returns SHAP values.

    Parameters
    ----------
    model : Any
        Trained regression model (HAR-RV wrapper or tree-based).
    X : pd.DataFrame
        Feature matrix.
    model_type : str
    background : pd.DataFrame | None
    top_k : int
        Number of features for summary plot.

    Returns
    -------
    shap.Explanation
    """
    sv = compute_shap_values(model, X, model_type=model_type, background=background)
    plot_summary(sv, max_display=top_k, plot_type="bar")
    return sv


# ===================================================================
# LSTM SHAP (Kernel-based)
# ===================================================================

def explain_lstm_prediction(
    predict_fn,
    X_background: np.ndarray,
    X_explain: np.ndarray,
    feature_names: Optional[List[str]] = None,
    n_samples: int = 50,
) -> shap.Explanation:
    """SHAP KernelExplainer for an LSTM model on flattened features.

    Since SHAP cannot natively handle 3-D LSTM inputs, we flatten
    the last time-step and use KernelExplainer.

    Parameters
    ----------
    predict_fn : callable
        Function that takes a 2-D array and returns predictions.
    X_background : np.ndarray  (N, F)
        Background data (flattened last timestep).
    X_explain : np.ndarray  (M, F)
        Samples to explain (flattened last timestep).
    feature_names : list[str] | None
    n_samples : int
        Number of background samples.

    Returns
    -------
    shap.Explanation
    """
    bg = shap.sample(pd.DataFrame(X_background), min(n_samples, len(X_background)))
    explainer = shap.KernelExplainer(predict_fn, bg)
    sv = explainer.shap_values(X_explain)

    explanation = shap.Explanation(
        values=sv,
        base_values=explainer.expected_value,
        data=X_explain,
        feature_names=feature_names,
    )
    logger.info("LSTM SHAP computed for %d samples.", len(X_explain))
    return explanation
