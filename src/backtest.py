"""
backtest.py — Strategy backtesting for BVC direction forecasts.

Implements a simple long/short (or long/cash) strategy driven by the
direction model signal.  Computes standard performance metrics and
plots an equity curve with drawdown.

Author:  Ali Ennouali
Created: 2025
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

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

TRADING_DAYS_PER_YEAR: int = 252


# ===================================================================
# Performance metrics
# ===================================================================

@dataclass
class BacktestMetrics:
    """Summary statistics for a backtest run."""
    total_return: float
    annualised_return: float
    annualised_volatility: float
    sharpe_ratio: float
    max_drawdown: float
    calmar_ratio: float
    win_rate: float
    n_trades: int


def _annualised_return(cum_ret: pd.Series) -> float:
    """Compute annualised return from a cumulative return series.

    Parameters
    ----------
    cum_ret : pd.Series

    Returns
    -------
    float
    """
    total = cum_ret.iloc[-1]
    n_years = len(cum_ret) / TRADING_DAYS_PER_YEAR
    if n_years <= 0 or total <= 0:
        return 0.0
    return float(total ** (1 / n_years) - 1)


def _max_drawdown(cum_ret: pd.Series) -> float:
    """Maximum drawdown from cumulative returns.

    Parameters
    ----------
    cum_ret : pd.Series
        Cumulative wealth curve (starts at 1).

    Returns
    -------
    float
        Maximum drawdown as a positive fraction.
    """
    peak = cum_ret.cummax()
    drawdown = (cum_ret - peak) / peak
    return float(drawdown.min())


def _drawdown_series(cum_ret: pd.Series) -> pd.Series:
    """Drawdown time-series.

    Parameters
    ----------
    cum_ret : pd.Series

    Returns
    -------
    pd.Series
    """
    peak = cum_ret.cummax()
    return (cum_ret - peak) / peak


# ===================================================================
# Backtester
# ===================================================================

class DirectionBacktest:
    """Event-driven backtest for a direction-signal strategy.

    Parameters
    ----------
    short_mode : {"short", "cash"}
        ``"short"`` — go short when signal = 0.
        ``"cash"`` — stay in cash when signal = 0.
    """

    def __init__(self, short_mode: Literal["short", "cash"] = "cash") -> None:
        self.short_mode = short_mode
        self.metrics: Optional[BacktestMetrics] = None
        self.equity: Optional[pd.Series] = None
        self.benchmark: Optional[pd.Series] = None
        self.drawdown: Optional[pd.Series] = None
        self.daily_returns: Optional[pd.Series] = None

    def run(
        self,
        prices: pd.Series,
        signals: pd.Series,
    ) -> BacktestMetrics:
        """Execute the backtest.

        Parameters
        ----------
        prices : pd.Series
            Close prices indexed by date.
        signals : pd.Series
            Binary direction signal (1 = long, 0 = short / cash),
            indexed by the *same* dates as prices.  Signal at date *t*
            determines the position taken at the **close** of *t*.

        Returns
        -------
        BacktestMetrics
            Computed strategy metrics.
        """
        # Align
        common = prices.index.intersection(signals.index)
        prices = prices.loc[common].sort_index()
        signals = signals.loc[common].sort_index()

        log_ret = np.log(prices / prices.shift(1)).dropna()
        signals = signals.reindex(log_ret.index).ffill().fillna(0)

        # Position: shift signal by 1 to avoid look-ahead
        position = signals.shift(1).fillna(0)

        if self.short_mode == "cash":
            strategy_ret = position * log_ret
        else:  # short
            # +1 when long, -1 when prediction=0
            pos_signed = position.replace(0, -1)
            strategy_ret = pos_signed * log_ret

        # Cumulative returns
        self.daily_returns = strategy_ret
        self.equity = np.exp(strategy_ret.cumsum())
        self.benchmark = np.exp(log_ret.cumsum())
        self.drawdown = _drawdown_series(self.equity)

        # Metrics
        ann_ret = _annualised_return(self.equity)
        ann_vol = float(strategy_ret.std() * np.sqrt(TRADING_DAYS_PER_YEAR))
        sharpe = ann_ret / ann_vol if ann_vol > 0 else 0.0
        mdd = _max_drawdown(self.equity)
        calmar = ann_ret / abs(mdd) if mdd != 0 else 0.0
        wins = (strategy_ret > 0).sum()
        total_trades = (strategy_ret != 0).sum()
        win_rate = wins / total_trades if total_trades > 0 else 0.0

        self.metrics = BacktestMetrics(
            total_return=float(self.equity.iloc[-1] - 1),
            annualised_return=ann_ret,
            annualised_volatility=ann_vol,
            sharpe_ratio=sharpe,
            max_drawdown=mdd,
            calmar_ratio=calmar,
            win_rate=float(win_rate),
            n_trades=int(total_trades),
        )
        logger.info("Backtest complete: Sharpe=%.3f  MaxDD=%.2f%%", sharpe, mdd * 100)
        return self.metrics

    # ---- Reporting -------------------------------------------------------

    def metrics_table(self) -> pd.DataFrame:
        """Return a one-row DataFrame of performance metrics.

        Returns
        -------
        pd.DataFrame
        """
        if self.metrics is None:
            raise RuntimeError("Run backtest first.")
        m = self.metrics
        return pd.DataFrame([{
            "Total Return": f"{m.total_return:+.2%}",
            "Ann. Return": f"{m.annualised_return:+.2%}",
            "Ann. Volatility": f"{m.annualised_volatility:.2%}",
            "Sharpe Ratio": f"{m.sharpe_ratio:.3f}",
            "Max Drawdown": f"{m.max_drawdown:.2%}",
            "Calmar Ratio": f"{m.calmar_ratio:.3f}",
            "Win Rate": f"{m.win_rate:.2%}",
            "# Trades": m.n_trades,
        }])

    def plot(self, title: str = "Backtest — Equity Curve") -> go.Figure:
        """Plot equity curve + drawdown chart.

        Parameters
        ----------
        title : str

        Returns
        -------
        plotly.graph_objects.Figure
        """
        if self.equity is None:
            raise RuntimeError("Run backtest first.")

        fig = make_subplots(
            rows=2, cols=1, shared_xaxes=True,
            row_heights=[0.7, 0.3],
            vertical_spacing=0.04,
            subplot_titles=["Equity Curve", "Drawdown"],
        )

        # Equity
        fig.add_trace(go.Scatter(
            x=self.equity.index, y=self.equity.values,
            mode="lines", name="Strategy",
            line=dict(color="#00CC96", width=2),
        ), row=1, col=1)

        fig.add_trace(go.Scatter(
            x=self.benchmark.index, y=self.benchmark.values,
            mode="lines", name="Buy & Hold",
            line=dict(color="#636EFA", width=1.5, dash="dot"),
        ), row=1, col=1)

        # Drawdown
        fig.add_trace(go.Scatter(
            x=self.drawdown.index, y=self.drawdown.values,
            mode="lines", name="Drawdown",
            fill="tozeroy",
            line=dict(color="#EF553B", width=1),
        ), row=2, col=1)

        fig.update_layout(
            title=title,
            template="plotly_dark",
            height=650,
            showlegend=True,
        )
        fig.update_yaxes(title_text="Cumulative Return", row=1, col=1)
        fig.update_yaxes(title_text="Drawdown", row=2, col=1)
        return fig
