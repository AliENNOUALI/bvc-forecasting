"""
features.py — Feature engineering for BVC forecasting.

Generates technical indicators, return features, lagged features,
macro features, and target variables from raw OHLCV data.

Author:  Ali Ennouali
Created: 2025
"""

from __future__ import annotations

import logging
from typing import List, Optional

import numpy as np
import pandas as pd
from ta import momentum, trend, volatility, volume

# ---------------------------------------------------------------------------
# Logger
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

SEED: int = 42
np.random.seed(SEED)

ANNUALISATION_FACTOR: float = np.sqrt(252)


# ===================================================================
# 1. Technical indicators
# ===================================================================

def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Append technical-analysis features to an OHLCV DataFrame.

    Indicators added:
        RSI(14), MACD(12,26,9), Bollinger Bands(20), ATR(14),
        OBV, Stochastic Oscillator, EMA(9,21,50,200).

    Parameters
    ----------
    df : pd.DataFrame
        Must contain columns ``Open, High, Low, Close, Volume``.

    Returns
    -------
    pd.DataFrame
        Original DataFrame with indicator columns appended.
    """
    df = df.copy()
    close = df["Close"]
    high = df["High"]
    low = df["Low"]
    vol = df["Volume"]

    # RSI
    df["RSI_14"] = momentum.RSIIndicator(close, window=14).rsi()

    # MACD
    macd_obj = trend.MACD(close, window_slow=26, window_fast=12, window_sign=9)
    df["MACD_12_26_9"] = macd_obj.macd()
    df["MACDh_12_26_9"] = macd_obj.macd_diff()
    df["MACDs_12_26_9"] = macd_obj.macd_signal()

    # Bollinger Bands
    bb = volatility.BollingerBands(close, window=20, window_dev=2)
    df["BBL_20_2.0"] = bb.bollinger_lband()
    df["BBM_20_2.0"] = bb.bollinger_mavg()
    df["BBU_20_2.0"] = bb.bollinger_hband()
    df["BBB_20_2.0"] = bb.bollinger_wband()
    df["BBP_20_2.0"] = bb.bollinger_pband()

    # ATR
    df["ATR_14"] = volatility.AverageTrueRange(high, low, close, window=14).average_true_range()

    # OBV
    df["OBV"] = volume.OnBalanceVolumeIndicator(close, vol).on_balance_volume()

    # Stochastic Oscillator
    stoch_obj = momentum.StochasticOscillator(high, low, close)
    df["STOCHk_14_3_3"] = stoch_obj.stoch()
    df["STOCHd_14_3_3"] = stoch_obj.stoch_signal()

    # EMAs
    for span in [9, 21, 50, 200]:
        df[f"EMA_{span}"] = trend.EMAIndicator(close, window=span).ema_indicator()

    logger.info("Technical indicators added (%d new columns).", df.shape[1])
    return df


# ===================================================================
# 2. Return features
# ===================================================================

def add_return_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute log-return and rolling statistics features.

    Features:
        - Log returns: 1d, 5d, 10d, 21d
        - Rolling mean and std of 1d log returns: 5d, 10d, 21d windows
        - Realized volatility: 21-day rolling std × √252

    Parameters
    ----------
    df : pd.DataFrame
        Must contain ``Close`` column.

    Returns
    -------
    pd.DataFrame
        DataFrame with return features appended.
    """
    df = df.copy()

    # Log returns
    df["log_ret_1d"] = np.log(df["Close"] / df["Close"].shift(1))
    for period in [5, 10, 21]:
        df[f"log_ret_{period}d"] = np.log(df["Close"] / df["Close"].shift(period))

    # Rolling mean & std of 1-day log return
    for window in [5, 10, 21]:
        df[f"ret_mean_{window}d"] = df["log_ret_1d"].rolling(window).mean()
        df[f"ret_std_{window}d"] = df["log_ret_1d"].rolling(window).std()

    # Realised volatility (annualised)
    df["realized_vol_21d"] = df["log_ret_1d"].rolling(21).std() * ANNUALISATION_FACTOR

    logger.info("Return features added.")
    return df


# ===================================================================
# 3. Lagged features
# ===================================================================

def add_lagged_features(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None,
    lags: Optional[List[int]] = None,
) -> pd.DataFrame:
    """Create lagged versions of selected columns.

    Parameters
    ----------
    df : pd.DataFrame
        Input features.
    columns : list[str] | None
        Columns to lag. Defaults to ``Close, Volume, RSI_14, realized_vol_21d``.
    lags : list[int] | None
        Lag periods. Defaults to ``[1, 2, 3, 5]``.

    Returns
    -------
    pd.DataFrame
        DataFrame with lagged columns appended.
    """
    df = df.copy()
    columns = columns or ["Close", "Volume", "RSI_14", "realized_vol_21d"]
    lags = lags or [1, 2, 3, 5]

    for col in columns:
        if col not in df.columns:
            logger.warning("Column '%s' not found — skipping lags.", col)
            continue
        for lag in lags:
            df[f"{col}_lag{lag}"] = df[col].shift(lag)

    logger.info("Lagged features added (cols=%d, lags=%s).", len(columns), lags)
    return df


# ===================================================================
# 4. Target variables
# ===================================================================

def add_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Create classification and regression target variables.

    Targets:
        - ``direction``: 1 if next-day log return > 0, else 0
        - ``fwd_realized_vol_21d``: 21-day *forward* realised volatility

    Parameters
    ----------
    df : pd.DataFrame
        Must contain ``Close`` and ``log_ret_1d``.

    Returns
    -------
    pd.DataFrame
        DataFrame with target columns appended.
    """
    df = df.copy()

    # Classification target: next-day direction
    next_log_ret = np.log(df["Close"].shift(-1) / df["Close"])
    df["direction"] = (next_log_ret > 0).astype(int)

    # Regression target: 21-day forward realized volatility
    # Shift the already-computed realized vol forward (non-leaking)
    df["fwd_realized_vol_21d"] = df["realized_vol_21d"].shift(-21)

    logger.info("Target variables added.")
    return df


# ===================================================================
# 5. Macro features
# ===================================================================

def add_macro_features(
    df: pd.DataFrame,
    macro_df: pd.DataFrame,
) -> pd.DataFrame:
    """Merge lagged macro / FX features into the main DataFrame.

    For each macro Close column, lag-1 and lag-5 values are added,
    as well as 1-day log returns of the macro variable.

    Parameters
    ----------
    df : pd.DataFrame
        Equity feature DataFrame (indexed by Date).
    macro_df : pd.DataFrame
        Macro DataFrame with columns like ``CL_F_Close``, ``GC_F_Close``, etc.

    Returns
    -------
    pd.DataFrame
        Merged DataFrame aligned on the equity date index.
    """
    df = df.copy()

    if macro_df.empty:
        logger.warning("Macro DataFrame is empty — skipping macro features.")
        return df

    # Work on a copy to avoid mutating the original macro DataFrame
    macro = macro_df.copy()

    # Only process the original Close columns (not derived ones)
    close_cols = [c for c in macro.columns if c.endswith("_Close")]
    for col in close_cols:
        prefix = col.replace("_Close", "")
        # Lag 1 and Lag 5
        macro[f"{prefix}_lag1"] = macro[col].shift(1)
        macro[f"{prefix}_lag5"] = macro[col].shift(5)
        # 1-day log return of the macro variable
        macro[f"{prefix}_logret1d"] = np.log(
            macro[col] / macro[col].shift(1)
        )

    # Replace -inf/inf from log(0) or division issues
    macro = macro.replace([np.inf, -np.inf], np.nan)

    # Merge on date (left join keeps equity index)
    df = df.join(macro, how="left")

    logger.info("Macro features merged (%d macro cols).", macro.shape[1])
    return df


# ===================================================================
# 6. Master builder
# ===================================================================

def build_feature_matrix(
    df: pd.DataFrame,
    macro_df: pd.DataFrame,
) -> pd.DataFrame:
    """End-to-end pipeline: raw OHLCV → model-ready feature matrix.

    Steps:
        1. Technical indicators
        2. Return features
        3. Lagged features
        4. Macro features
        5. Target variables
        6. Drop rows with any NaN

    Parameters
    ----------
    df : pd.DataFrame
        Raw OHLCV data for a single equity ticker.
    macro_df : pd.DataFrame
        Wide macro DataFrame (output of ``load_macro_data``).

    Returns
    -------
    pd.DataFrame
        Clean, model-ready DataFrame with no NaN values.
    """
    logger.info("Building feature matrix …")

    df = add_technical_indicators(df)
    df = add_return_features(df)
    df = add_lagged_features(df)
    df = add_macro_features(df, macro_df)
    df = add_targets(df)

    before = len(df)
    df = df.dropna()
    after = len(df)
    logger.info(
        "Feature matrix ready: %d rows  (%d dropped due to NaN), %d columns.",
        after, before - after, df.shape[1],
    )
    return df


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from src.data_loader import load_all_tickers, load_macro_data

    tickers = load_all_tickers()
    macro = load_macro_data()

    for name, raw_df in tickers.items():
        if name in [t.replace("=", "_").replace("/", "_") for t in [
            "EURUSD_X", "MAD_X", "CL_F", "GC_F"
        ]]:
            continue  # skip macro tickers
        feat = build_feature_matrix(raw_df, macro)
        print(f"{name:15s}  shape={feat.shape}")
