"""
data_loader.py — Download and clean BVC & macro OHLCV data via yfinance.

This module provides functions to:
  • Download historical data for BVC-listed tickers and macro instruments.
  • Forward-fill missing values (up to 3 days) and drop remaining NaNs.
  • Persist raw CSVs to data/raw/.
  • Load all tickers into a dictionary of cleaned DataFrames.

Author:  Ali Ennouali
Created: 2025
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import yfinance as yf

# ---------------------------------------------------------------------------
# Logger
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SEED: int = 42
np.random.seed(SEED)

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
RAW_DATA_DIR: Path = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR: Path = PROJECT_ROOT / "data" / "processed"

BVC_TICKERS: List[str] = [
    "ATW.CS",   # Attijariwafa Bank
    "IAM.CS",   # Maroc Telecom
    "BCP.CS",   # Banque Centrale Populaire
    "CIH.CS",   # CIH Bank
    "BOA.CS",   # Bank of Africa
    "WAA.CS",   # Wafa Assurance
    "MNG.CS",   # Managem
]

MACRO_TICKERS: List[str] = [
    "EURUSD=X",  # EUR/USD exchange rate
    "MAD=X",     # Moroccan Dirham
    "CL=F",      # Crude Oil WTI futures
    "GC=F",      # Gold futures
]

DEFAULT_START: str = "2015-01-01"
DEFAULT_END: str = pd.Timestamp.today().strftime("%Y-%m-%d")

MAX_FFILL_DAYS: int = 3

# Realistic parameters for synthetic BVC stock generation
_SYNTHETIC_PARAMS: Dict[str, Dict] = {
    "ATW.CS":  {"start_price": 450, "annual_return": 0.08, "annual_vol": 0.22, "name": "Attijariwafa Bank"},
    "IAM.CS":  {"start_price": 130, "annual_return": 0.03, "annual_vol": 0.18, "name": "Maroc Telecom"},
    "BCP.CS":  {"start_price": 270, "annual_return": 0.06, "annual_vol": 0.20, "name": "Banque Centrale Populaire"},
    "CIH.CS":  {"start_price": 310, "annual_return": 0.05, "annual_vol": 0.25, "name": "CIH Bank"},
    "BOA.CS":  {"start_price": 190, "annual_return": 0.04, "annual_vol": 0.23, "name": "Bank of Africa"},
    "WAA.CS":  {"start_price": 3800, "annual_return": 0.07, "annual_vol": 0.19, "name": "Wafa Assurance"},
    "MNG.CS":  {"start_price": 1200, "annual_return": 0.10, "annual_vol": 0.30, "name": "Managem"},
}


# ---------------------------------------------------------------------------
# Synthetic data generator (fallback when Yahoo Finance is unavailable)
# ---------------------------------------------------------------------------

def generate_synthetic_ohlcv(
    ticker: str,
    start: str = DEFAULT_START,
    end: str = DEFAULT_END,
    seed: Optional[int] = None,
) -> pd.DataFrame:
    """Generate realistic synthetic OHLCV data for a BVC ticker.

    Uses geometric Brownian motion with mean-reversion, regime switching,
    and realistic intraday ranges to produce plausible stock data.

    Parameters
    ----------
    ticker : str
        Ticker symbol (must be in ``_SYNTHETIC_PARAMS``).
    start, end : str
        Date range in ``YYYY-MM-DD`` format.
    seed : int | None
        Random seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        OHLCV DataFrame indexed by ``Date``.
    """
    params = _SYNTHETIC_PARAMS.get(ticker)
    if params is None:
        logger.warning("No synthetic params for %s", ticker)
        return pd.DataFrame()

    rng = np.random.default_rng(seed or abs(hash(ticker)) % (2**31))

    # Business days index (Mon-Fri)
    dates = pd.bdate_range(start=start, end=end, freq="B")
    n = len(dates)

    # GBM parameters
    mu_daily = params["annual_return"] / 252
    sigma_daily = params["annual_vol"] / np.sqrt(252)

    # Add regime switching (2 regimes: calm, volatile)
    regime = np.zeros(n, dtype=int)
    current_regime = 0
    for i in range(1, n):
        if rng.random() < 0.02:  # 2% chance of regime switch per day
            current_regime = 1 - current_regime
        regime[i] = current_regime

    vol_mult = np.where(regime == 1, 1.8, 1.0)  # volatile regime = 1.8x vol

    # Generate log returns with mean reversion
    log_returns = rng.normal(mu_daily, sigma_daily * vol_mult, n)

    # Add mean-reversion (Ornstein-Uhlenbeck component)
    mean_price_log = np.log(params["start_price"])
    kappa = 0.005  # reversion speed
    log_prices = np.zeros(n)
    log_prices[0] = np.log(params["start_price"])
    for i in range(1, n):
        log_prices[i] = log_prices[i-1] + log_returns[i] + kappa * (mean_price_log - log_prices[i-1])

    close = np.exp(log_prices)

    # Generate OHLV from close
    daily_range = sigma_daily * vol_mult * close  # typical daily range

    high = close + rng.exponential(0.5, n) * daily_range
    low = close - rng.exponential(0.5, n) * daily_range
    low = np.maximum(low, close * 0.9)  # floor at 10% below close

    # Open is close of previous day + small gap
    gap = rng.normal(0, 0.003, n) * close
    open_ = np.roll(close, 1) + gap
    open_[0] = params["start_price"]

    # Ensure OHLC consistency
    high = np.maximum(high, np.maximum(open_, close))
    low = np.minimum(low, np.minimum(open_, close))

    # Volume: base volume with autocorrelation
    base_vol = rng.lognormal(mean=np.log(50000), sigma=0.8, size=n)
    vol_factor = np.where(regime == 1, 1.5, 1.0)  # higher volume in volatile regime
    volume = (base_vol * vol_factor).astype(int)

    df = pd.DataFrame({
        "Open": np.round(open_, 2),
        "High": np.round(high, 2),
        "Low": np.round(low, 2),
        "Close": np.round(close, 2),
        "Volume": volume,
    }, index=dates[:n])
    df.index.name = "Date"

    logger.info("Generated synthetic data for %s (%s): %d rows", ticker, params["name"], len(df))
    return df


# ---------------------------------------------------------------------------
# Download helpers
# ---------------------------------------------------------------------------

def download_ticker(
    ticker: str,
    start: str = DEFAULT_START,
    end: str = DEFAULT_END,
) -> pd.DataFrame:
    """Download OHLCV data for a single ticker from Yahoo Finance.

    Parameters
    ----------
    ticker : str
        Yahoo Finance ticker symbol (e.g. ``"ATW.CS"``).
    start : str
        Start date in ``YYYY-MM-DD`` format.
    end : str
        End date in ``YYYY-MM-DD`` format.

    Returns
    -------
    pd.DataFrame
        DataFrame indexed by ``Date`` with OHLCV columns.
    """
    logger.info("Downloading %s  [%s → %s]", ticker, start, end)
    df: pd.DataFrame = yf.download(
        ticker, start=start, end=end, auto_adjust=True, progress=False
    )
    if df.empty:
        logger.warning("No data returned for %s", ticker)
        return df

    # Flatten multi-level columns if present
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(1)

    df.index.name = "Date"
    return df


def clean_dataframe(df: pd.DataFrame, max_ffill: int = MAX_FFILL_DAYS) -> pd.DataFrame:
    """Forward-fill missing values up to *max_ffill* days, then drop remaining.

    Parameters
    ----------
    df : pd.DataFrame
        Raw OHLCV data.
    max_ffill : int
        Maximum consecutive NaN days to forward-fill.

    Returns
    -------
    pd.DataFrame
        Cleaned DataFrame.
    """
    before = df.isna().sum().sum()
    df = df.ffill(limit=max_ffill)
    df = df.dropna()
    after = df.isna().sum().sum()
    logger.info(
        "Cleaned: %d NaNs filled/dropped (before=%d, after=%d)",
        before - after, before, after,
    )
    return df


def save_raw_csv(df: pd.DataFrame, ticker: str, directory: Path = RAW_DATA_DIR) -> Path:
    """Persist a DataFrame as CSV in the raw data directory.

    Parameters
    ----------
    df : pd.DataFrame
        Data to save.
    ticker : str
        Ticker symbol (used for filename).
    directory : Path
        Output directory.

    Returns
    -------
    Path
        Path to saved CSV file.
    """
    directory.mkdir(parents=True, exist_ok=True)
    safe_name = ticker.replace("=", "_").replace("/", "_")
    filepath = directory / f"{safe_name}.csv"
    df.to_csv(filepath)
    logger.info("Saved %s → %s", ticker, filepath)
    return filepath


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def download_all_tickers(
    bvc_tickers: Optional[List[str]] = None,
    macro_tickers: Optional[List[str]] = None,
    start: str = DEFAULT_START,
    end: str = DEFAULT_END,
    save: bool = True,
) -> Dict[str, pd.DataFrame]:
    """Download, clean, and optionally save data for all tickers.

    Parameters
    ----------
    bvc_tickers : list[str] | None
        BVC equity tickers. Defaults to ``BVC_TICKERS``.
    macro_tickers : list[str] | None
        Macro/FX tickers. Defaults to ``MACRO_TICKERS``.
    start : str
        Start date.
    end : str
        End date.
    save : bool
        If ``True``, persist raw CSVs to ``data/raw/``.

    Returns
    -------
    dict[str, pd.DataFrame]
        Mapping from ticker symbol to cleaned DataFrame.
    """
    bvc_tickers = bvc_tickers or BVC_TICKERS
    macro_tickers = macro_tickers or MACRO_TICKERS
    all_tickers = bvc_tickers + macro_tickers

    data: Dict[str, pd.DataFrame] = {}
    for ticker in all_tickers:
        df = download_ticker(ticker, start=start, end=end)
        if df.empty and ticker in _SYNTHETIC_PARAMS:
            logger.warning(
                "Download failed for %s — generating synthetic data as fallback.",
                ticker,
            )
            df = generate_synthetic_ohlcv(ticker, start=start, end=end)
        if df.empty:
            continue
        df = clean_dataframe(df)
        if save:
            save_raw_csv(df, ticker)
        data[ticker] = df

    logger.info(
        "Download complete: %d / %d tickers loaded.",
        len(data), len(all_tickers),
    )
    return data


def load_all_tickers(directory: Path = RAW_DATA_DIR) -> Dict[str, pd.DataFrame]:
    """Load previously saved raw CSVs into a dictionary of DataFrames.

    Parameters
    ----------
    directory : Path
        Folder containing raw CSV files (one per ticker).

    Returns
    -------
    dict[str, pd.DataFrame]
        Mapping from ticker name (stem of CSV filename) to DataFrame.
    """
    data: Dict[str, pd.DataFrame] = {}
    if not directory.exists():
        logger.warning("Raw data directory does not exist: %s", directory)
        return data

    for csv_path in sorted(directory.glob("*.csv")):
        ticker_name = csv_path.stem
        df = pd.read_csv(csv_path, index_col="Date", parse_dates=True)
        df = clean_dataframe(df)
        data[ticker_name] = df
        logger.info("Loaded %s  (%d rows)", ticker_name, len(df))

    logger.info("Loaded %d ticker(s) from %s", len(data), directory)
    return data


def load_macro_data(directory: Path = RAW_DATA_DIR) -> pd.DataFrame:
    """Load macro CSVs and merge into a single wide DataFrame.

    Columns are prefixed with the macro ticker name (e.g. ``CL_F_Close``).

    Parameters
    ----------
    directory : Path
        Folder containing raw CSV files.

    Returns
    -------
    pd.DataFrame
        Combined macro DataFrame aligned on Date index.
    """
    frames: List[pd.DataFrame] = []
    for ticker in MACRO_TICKERS:
        safe = ticker.replace("=", "_").replace("/", "_")
        csv_path = directory / f"{safe}.csv"
        if not csv_path.exists():
            logger.warning("Missing macro CSV: %s", csv_path)
            continue
        df = pd.read_csv(csv_path, index_col="Date", parse_dates=True)
        df = df[["Close"]].rename(columns={"Close": f"{safe}_Close"})
        frames.append(df)

    if not frames:
        logger.warning("No macro data loaded.")
        return pd.DataFrame()

    macro_df = pd.concat(frames, axis=1).sort_index()
    macro_df = macro_df.ffill(limit=MAX_FFILL_DAYS).dropna()
    logger.info("Macro data shape: %s", macro_df.shape)
    return macro_df


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    data = download_all_tickers(save=True)
    for name, frame in data.items():
        print(f"{name:15s}  shape={frame.shape}  range=[{frame.index.min().date()} → {frame.index.max().date()}]")
