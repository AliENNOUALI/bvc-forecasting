# BVC Stock Price Direction & Volatility Forecasting

> A production-grade machine learning project for forecasting stock price direction
> and volatility on the **Casablanca Stock Exchange (Bourse des Valeurs de Casablanca)**.

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

---

## Business Motivation

Morocco's capital market has grown significantly, yet quantitative tooling for BVC
equities remains limited compared to developed markets. This project delivers:

- **Directional signals** — next-day up/down classification to support tactical
  trading and risk overlay decisions.
- **Volatility forecasts** — 21-day forward realised volatility estimates for
  portfolio risk management, option pricing proxies, and VaR computations.
- **Explainability** — SHAP-based feature attribution so that portfolio managers
  and risk committees can understand *why* the model is flagging a signal.

The work is structured as a consulting-grade deliverable, ready to present to
asset management clients, internal risk teams, or banking supervisors.

---

## Architecture

```
┌────────────────────────────────────────────────────────────┐
│                    DATA LAYER                              │
│  yfinance → OHLCV (7 BVC tickers + 4 macro instruments)   │
│  data/raw/*.csv  →  data/processed/features_*.csv          │
└────────────────┬───────────────────────────────────────────┘
                 │
┌────────────────▼───────────────────────────────────────────┐
│               FEATURE ENGINEERING                          │
│  ta-lib indicators    │ Return stats │ Lagged features     │
│  Macro FX/commodities │ Targets (direction + fwd vol)      │
└────────────────┬───────────────────────────────────────────┘
                 │
       ┌─────────┴──────────┐
       ▼                    ▼
┌──────────────┐   ┌────────────────┐
│  DIRECTION   │   │  VOLATILITY    │
│  MODELS      │   │  MODELS        │
│              │   │                │
│ • XGBoost    │   │ • GARCH(1,1)   │
│ • LightGBM   │   │ • GJR-GARCH    │
│ • LSTM+Attn  │   │ • HAR-RV (OLS) │
│              │   │ • LSTM          │
└──────┬───────┘   └───────┬────────┘
       │                   │
       └─────────┬─────────┘
                 │
┌────────────────▼───────────────────────────────────────────┐
│              EVALUATION & INSIGHT                          │
│  Walk-forward validation │ SHAP explainability             │
│  Backtest (Long/Cash & Long/Short) │ HMM regime detection  │
└────────────────┬───────────────────────────────────────────┘
                 │
┌────────────────▼───────────────────────────────────────────┐
│             STREAMLIT DASHBOARD                            │
│  Market Overview │ Direction │ Volatility │ Backtest        │
└────────────────────────────────────────────────────────────┘
```

---

## Project Structure

```
bvc-forecasting/
├── data/
│   ├── raw/               ← downloaded OHLCV CSVs
│   └── processed/         ← feature matrices & predictions
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_features.ipynb
│   ├── 03_direction_models.ipynb
│   ├── 04_volatility_models.ipynb
│   └── 05_explainability.ipynb
├── src/
│   ├── __init__.py
│   ├── data_loader.py     ← yfinance download + cleaning
│   ├── features.py        ← full feature engineering pipeline
│   ├── backtest.py        ← strategy backtesting engine
│   ├── explain.py         ← SHAP explainability utilities
│   └── models/
│       ├── __init__.py
│       ├── direction.py   ← XGBoost / LightGBM / LSTM classifiers
│       └── volatility.py  ← GARCH / GJR / HAR-RV / LSTM regressors
├── app/
│   └── streamlit_app.py   ← interactive dashboard
├── reports/
│   ├── case_study.md                      ← consulting-style deliverable
│   ├── rapport_prediction_boursiere.tex   ← academic report (French)
│   ├── rapport_prediction_boursiere.pdf   ← compiled PDF
│   └── rapport_technique.tex              ← technical appendix (French)
├── requirements.txt
└── README.md
```

---

## Setup

```bash
# 1. Clone
git clone https://github.com/aliennouali/bvc-forecasting.git
cd bvc-forecasting

# 2. Create virtual environment
python -m venv .venv
source .venv/bin/activate   # macOS / Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download data
python -m src.data_loader

# 5. Run notebooks in order (01 → 05)
jupyter lab notebooks/

# 6. Launch dashboard
streamlit run app/streamlit_app.py
```

---

## Results Summary

| Model | Task | Metric | Value (avg) |
|---|---|---|---|
| XGBoost (Optuna) | Direction | AUC-ROC | ~ 0.53 – 0.58 |
| LightGBM | Direction | AUC-ROC | ~ 0.52 – 0.57 |
| LSTM + Attention | Direction | AUC-ROC | ~ 0.50 – 0.55 |
| GARCH(1,1) | Volatility | RMSE | context-dependent |
| GJR-GARCH | Volatility | RMSE | context-dependent |
| HAR-RV | Volatility | RMSE | academic benchmark |
| LSTM Vol | Volatility | RMSE | context-dependent |

> **Note:** Exact metrics depend on ticker and market conditions. BVC equities
> are less liquid than major exchanges, which limits predictability; AUC-ROC
> values above 0.55 on walk-forward validation are noteworthy.

---

## Key Findings

1. **Gradient boosting models (XGBoost / LightGBM)** consistently outperform the
   LSTM for direction prediction on BVC data — likely due to the relatively small
   dataset size and low signal-to-noise ratio.

2. **SHAP analysis** reveals that momentum indicators (RSI, MACD) and short-term
   return features (1d, 5d log returns) are the strongest contributors.

3. **GJR-GARCH** outperforms vanilla GARCH on most tickers, confirming the
   presence of leverage effects (bad news increases vol more than good news).

4. **HAR-RV** provides a strong, interpretable baseline for volatility that is
   competitive with deep learning in low-data regimes.

5. **HMM regime detection** identifies 3 clear states (bull/bear/sideways) and
   training separate models per regime shows marginal improvement.

---

## Limitations & Next Steps

- **Liquidity** — Some BVC tickers have thin trading volumes; results should be
  validated with transaction cost modelling.
- **Alternative data** — Incorporating news sentiment (Arabic NLP), order-book
  data, or analyst revisions could improve signals.
- **Ensemble** — A stacking ensemble of gradient boosting + LSTM + regime HMM
  could lift overall performance.
- **Deployment** — The Streamlit dashboard could be containerised (Docker) and
  deployed on cloud with scheduled data refresh.

---

## License

MIT — see [LICENSE](LICENSE) for details.

---

*Built by Ali Ennouali as a portfolio project targeting quantitative finance
roles in consulting and asset management.*
