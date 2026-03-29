"""
streamlit_app.py — BVC Forecasting Dashboard.

A dark-themed, multi-page Streamlit app with:
    Page 1  Market Overview   — candlestick / volume / macro panel
    Page 2  Direction Forecast — prediction + SHAP waterfall
    Page 3  Volatility Forecast — multi-model overlay + gauge
    Page 4  Backtest Results  — equity curve + metrics

Launch:
    streamlit run app/streamlit_app.py

Author:  Ali Ennouali
Created: 2025
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

# ---------------------------------------------------------------------------
# Path setup so we can import src.*
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import (
    BVC_TICKERS,
    MACRO_TICKERS,
    RAW_DATA_DIR,
    load_all_tickers,
    load_macro_data,
)

# ---------------------------------------------------------------------------
# Streamlit config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="BVC Forecasting Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Dark theme CSS
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    /* Dark background */
    .stApp { background-color: #0E1117; }
    [data-testid="stSidebar"] { background-color: #161B22; }
    h1, h2, h3, h4 { color: #E6EDF3; }
    [data-testid="stMetricLabel"] { color: #8B949E !important; }
    [data-testid="stMetricValue"] { color: #58A6FF !important; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ===================================================================
# Data loading (cached)
# ===================================================================

@st.cache_data(ttl=3600, show_spinner="Loading market data …")
def load_data():
    """Load BVC and macro data from CSV cache."""
    tickers = load_all_tickers()
    macro = load_macro_data()
    return tickers, macro


# ===================================================================
# Sidebar — Navigation
# ===================================================================

page = st.sidebar.radio(
    "📊 Navigation",
    ["Market Overview", "Direction Forecast", "Volatility Forecast", "Backtest Results"],
)


# ===================================================================
# Page 1 — Market Overview
# ===================================================================

def page_market_overview() -> None:
    st.title("🏛️ Market Overview — Casablanca Stock Exchange")

    tickers, macro = load_data()

    if not tickers:
        st.warning("No data found.  Run `python -m src.data_loader` first to download CSVs.")
        return

    # Ticker selector
    bvc_names = [k for k in tickers if k not in
                 ["EURUSD_X", "MAD_X", "CL_F", "GC_F"]]
    selected = st.sidebar.selectbox("Select BVC Ticker", bvc_names)
    df = tickers.get(selected)

    if df is None or df.empty:
        st.error(f"No data for {selected}.")
        return

    # --- Candlestick chart ---
    st.subheader(f"{selected} — OHLC Candlestick")
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True,
        row_heights=[0.75, 0.25],
        vertical_spacing=0.03,
    )
    fig.add_trace(go.Candlestick(
        x=df.index, open=df["Open"], high=df["High"],
        low=df["Low"], close=df["Close"], name="OHLC",
    ), row=1, col=1)

    fig.add_trace(go.Bar(
        x=df.index, y=df["Volume"], name="Volume",
        marker_color="rgba(99,110,250,0.5)",
    ), row=2, col=1)
    fig.update_layout(
        template="plotly_dark", height=600,
        xaxis_rangeslider_visible=False,
        showlegend=False,
    )
    st.plotly_chart(fig, width="stretch")

    # --- Macro panel ---
    st.subheader("🌍 Macro Indicators")
    if not macro.empty:
        cols = st.columns(len(macro.columns))
        for idx, col_name in enumerate(macro.columns):
            with cols[idx]:
                latest = macro[col_name].iloc[-1]
                prev = macro[col_name].iloc[-2] if len(macro) > 1 else latest
                delta = latest - prev
                st.metric(col_name.replace("_Close", ""), f"{latest:.4f}", f"{delta:+.4f}")

        # Sparkline
        fig_macro = go.Figure()
        for col_name in macro.columns:
            fig_macro.add_trace(go.Scatter(
                x=macro.index, y=macro[col_name],
                mode="lines", name=col_name.replace("_Close", ""),
            ))
        fig_macro.update_layout(template="plotly_dark", height=350, title="Macro Trends")
        st.plotly_chart(fig_macro, width="stretch")
    else:
        st.info("Macro data not available.")


# ===================================================================
# Page 2 — Direction Forecast
# ===================================================================

def page_direction_forecast() -> None:
    st.title("🔮 Direction Forecast")

    tickers, macro = load_data()
    bvc_names = [k for k in tickers if k not in
                 ["EURUSD_X", "MAD_X", "CL_F", "GC_F"]]

    selected = st.sidebar.selectbox("Ticker", bvc_names, key="dir_ticker")
    model_choice = st.sidebar.selectbox("Model", ["XGBoost", "LightGBM", "LSTM"], key="dir_model")

    st.info(
        "To see live predictions, train the models using notebook "
        "`03_direction_models.ipynb` and export predictions to "
        "`data/processed/`.  The dashboard will load them automatically."
    )

    # Try to load pre-computed predictions
    pred_path = PROJECT_ROOT / "data" / "processed" / f"direction_preds_{selected}.csv"
    if pred_path.exists():
        preds = pd.read_csv(pred_path, index_col="Date", parse_dates=True)
        model_col = f"{model_choice}_prob"
        if model_col in preds.columns:
            latest = preds[model_col].iloc[-1]
            direction = "⬆️ LONG" if latest > 0.5 else "⬇️ SHORT / CASH"
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Next-Day Direction", direction)
            with col2:
                st.metric("Confidence", f"{abs(latest - 0.5) * 2:.1%}")

            # Probability time-series
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=preds.index, y=preds[model_col],
                mode="lines", name="P(Up)",
                line=dict(color="#00CC96"),
            ))
            fig.add_hline(y=0.5, line_dash="dash", line_color="grey")
            fig.update_layout(template="plotly_dark", height=350,
                              title=f"{model_choice} — P(Direction = Up)")
            st.plotly_chart(fig, width="stretch")
        else:
            st.warning(f"Column `{model_col}` not found in predictions file.")
    else:
        st.warning("No pre-computed predictions found.  Train models first.")

    # SHAP waterfall (placeholder)
    st.subheader("SHAP Waterfall — Last Prediction")
    shap_path = PROJECT_ROOT / "data" / "processed" / f"shap_{selected}.csv"
    if shap_path.exists():
        shap_df = pd.read_csv(shap_path)
        st.dataframe(shap_df.tail(20))
    else:
        st.info("Run `05_explainability.ipynb` to generate SHAP artefacts.")


# ===================================================================
# Page 3 — Volatility Forecast
# ===================================================================

def page_volatility_forecast() -> None:
    st.title("📉 Volatility Forecast")

    tickers, macro = load_data()
    bvc_names = [k for k in tickers if k not in
                 ["EURUSD_X", "MAD_X", "CL_F", "GC_F"]]

    selected = st.sidebar.selectbox("Ticker", bvc_names, key="vol_ticker")

    vol_path = PROJECT_ROOT / "data" / "processed" / f"vol_preds_{selected}.csv"
    if vol_path.exists():
        vol_df = pd.read_csv(vol_path, index_col="Date", parse_dates=True)

        # Multi-model chart
        fig = go.Figure()
        for col in vol_df.columns:
            fig.add_trace(go.Scatter(
                x=vol_df.index, y=vol_df[col],
                mode="lines", name=col,
            ))
        fig.update_layout(template="plotly_dark", height=450,
                          title=f"{selected} — Volatility Forecasts")
        st.plotly_chart(fig, width="stretch")

        # Current vol regime
        latest_vol = vol_df.iloc[-1].mean()
        if latest_vol < 0.15:
            regime, color = "LOW", "🟢"
        elif latest_vol < 0.30:
            regime, color = "MEDIUM", "🟡"
        else:
            regime, color = "HIGH", "🔴"

        col1, col2 = st.columns(2)
        with col1:
            st.metric("Current Vol Regime", f"{color} {regime}")
        with col2:
            st.metric("Annualised Vol (avg)", f"{latest_vol:.2%}")

        # Gauge chart
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=latest_vol * 100,
            title={"text": "Annualised Volatility (%)"},
            gauge={
                "axis": {"range": [0, 60]},
                "bar": {"color": "#636EFA"},
                "steps": [
                    {"range": [0, 15], "color": "#1B4332"},
                    {"range": [15, 30], "color": "#6B4226"},
                    {"range": [30, 60], "color": "#6B1A1A"},
                ],
            },
        ))
        fig_gauge.update_layout(template="plotly_dark", height=300)
        st.plotly_chart(fig_gauge, width="stretch")
    else:
        st.warning("No volatility predictions found.  Run `04_volatility_models.ipynb`.")


# ===================================================================
# Page 4 — Backtest Results
# ===================================================================

def page_backtest() -> None:
    st.title("🏦 Backtest Results")

    tickers, _ = load_data()
    bvc_names = [k for k in tickers if k not in
                 ["EURUSD_X", "MAD_X", "CL_F", "GC_F"]]

    selected = st.sidebar.selectbox("Ticker", bvc_names, key="bt_ticker")

    bt_path = PROJECT_ROOT / "data" / "processed" / f"backtest_{selected}.csv"
    if bt_path.exists():
        bt = pd.read_csv(bt_path, index_col="Date", parse_dates=True)

        # Equity curve
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                            row_heights=[0.7, 0.3], vertical_spacing=0.04)
        if "strategy" in bt.columns:
            fig.add_trace(go.Scatter(
                x=bt.index, y=bt["strategy"],
                mode="lines", name="Strategy", line=dict(color="#00CC96"),
            ), row=1, col=1)
        if "benchmark" in bt.columns:
            fig.add_trace(go.Scatter(
                x=bt.index, y=bt["benchmark"],
                mode="lines", name="Buy & Hold",
                line=dict(color="#636EFA", dash="dot"),
            ), row=1, col=1)
        if "drawdown" in bt.columns:
            fig.add_trace(go.Scatter(
                x=bt.index, y=bt["drawdown"],
                fill="tozeroy", name="Drawdown",
                line=dict(color="#EF553B"),
            ), row=2, col=1)
        fig.update_layout(template="plotly_dark", height=600, title="Equity Curve")
        st.plotly_chart(fig, width="stretch")

        # Metrics table
        metrics_path = PROJECT_ROOT / "data" / "processed" / f"backtest_metrics_{selected}.csv"
        if metrics_path.exists():
            st.subheader("Performance Metrics")
            metrics = pd.read_csv(metrics_path)
            st.dataframe(metrics, width="stretch")
    else:
        st.warning("No backtest results found.  Run backtesting in the notebooks first.")


# ===================================================================
# Router
# ===================================================================

if page == "Market Overview":
    page_market_overview()
elif page == "Direction Forecast":
    page_direction_forecast()
elif page == "Volatility Forecast":
    page_volatility_forecast()
elif page == "Backtest Results":
    page_backtest()
