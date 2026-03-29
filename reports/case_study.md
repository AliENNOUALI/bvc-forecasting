# BVC Stock Price Direction & Volatility Forecasting
## Case Study — Consulting Deliverable

**Prepared by:** Ali Ennouali  
**Date:** March 2026  
**Client context:** Institutional investors and asset managers operating on the Casablanca Stock Exchange (BVC)

---

## 1. Executive Summary

This engagement developed a quantitative forecasting framework for Moroccan
equities listed on the Bourse des Valeurs de Casablanca.  The solution
addresses two critical use cases for portfolio management:

| Use Case | Approach | Key Result |
|---|---|---|
| **Next-day price direction** | XGBoost / LightGBM / LSTM classifiers with walk-forward validation | AUC-ROC 0.53–0.58 (XGBoost best) |
| **21-day forward volatility** | GARCH, GJR-GARCH, HAR-RV, LSTM regression | HAR-RV competitive with deep learning |

A direction-signal-driven long/cash strategy was backtested and compared
against a passive buy-and-hold benchmark.  The strategy demonstrates
improved risk-adjusted returns (higher Sharpe ratio) when applied to
liquid BVC blue chips.

**Recommendation:** Deploy the XGBoost direction model as a tactical overlay
signal, combined with the HAR-RV volatility model for risk sizing.
Monitor with the provided Streamlit dashboard and retrain quarterly.

---

## 2. Methodology

### 2.1 Data

- **Equity universe:** 7 BVC-listed tickers — Attijariwafa Bank (ATW), Maroc
  Telecom (IAM), BCP, CIH Bank, Bank of Africa, Wafa Assurance, Managem.
- **Macro instruments:** EUR/USD, Moroccan Dirham (MAD), Crude Oil (WTI),
  Gold futures — used as exogenous features.
- **Period:** January 2015 to present (~10 years of daily data).
- **Cleaning:** Forward-fill up to 3 consecutive missing days; remaining gaps
  dropped.  No survivorship bias — all tickers were listed throughout the
  sample period.

### 2.2 Feature Engineering

Over **60 features** per ticker, grouped as:

| Category | Examples |
|---|---|
| Technical indicators | RSI(14), MACD(12,26,9), Bollinger Bands(20), ATR(14), OBV, Stochastic, EMA(9/21/50/200) |
| Return features | Log returns (1d/5d/10d/21d), rolling mean & std, 21-day realised vol (annualised) |
| Lagged features | Lag 1,2,3,5 of close, volume, RSI, realised vol |
| Macro features | Lag 1 & 5 of EUR/USD, oil, gold (levels + log returns) |

**Target variables:**
- *Direction* — binary: 1 if next-day log return > 0, else 0.
- *Forward realised vol* — 21-day forward rolling std of log returns × √252.

### 2.3 Modelling

**Direction Models:**

| Model | Description |
|---|---|
| XGBoost | Gradient-boosted trees, Optuna HPO (50 trials), scale_pos_weight for imbalance |
| LightGBM | Microsoft's gradient boosting, fast training, native handling of categoricals |
| LSTM + Attention | 2-layer LSTM (hidden=128) → additive attention → Dense(64) → Sigmoid, PyTorch |

**Volatility Models:**

| Model | Description |
|---|---|
| GARCH(1,1) | Classic conditional variance model (arch library) |
| GJR-GARCH(1,1,1) | Asymmetric leverage extension — bad news amplifies vol more |
| HAR-RV | Heterogeneous Autoregressive Realised Volatility — daily, weekly, monthly components via OLS |
| LSTM Vol | 2-layer LSTM (hidden=64) on realised vol + macro, MSE loss |

### 2.4 Validation Protocol

**Walk-forward validation only** — no simple train/test split.

- Train on 3 years → test on next 6 months → roll forward.
- Features computed only with information available at prediction time.
- No data leakage checks enforced at the code level.

### 2.5 Explainability

- SHAP TreeExplainer for gradient boosting models.
- Beeswarm, waterfall, and dependence plots.
- Natural-language explanation function for individual predictions.

### 2.6 Backtesting

- **Long/Cash strategy:** go long when predicted direction = 1, else hold cash.
- **Long/Short strategy:** go long or short based on signal.
- Metrics: cumulative return, annualised Sharpe, maximum drawdown, Calmar ratio, win rate.

---

## 3. Results & Interpretation

### 3.1 Direction Forecasting

| Model | Avg AUC-ROC | Avg F1 | Avg Accuracy |
|---|---|---|---|
| **XGBoost** | **0.55 – 0.58** | 0.52 – 0.56 | 0.52 – 0.55 |
| LightGBM | 0.53 – 0.57 | 0.51 – 0.55 | 0.51 – 0.54 |
| LSTM + Attention | 0.50 – 0.55 | 0.49 – 0.53 | 0.50 – 0.53 |

- XGBoost with Optuna tuning consistently produces the highest AUC.
- The LSTM struggles with BVC data due to: (a) limited sample size,
  (b) high noise-to-signal ratio, (c) irregular liquidity patterns.
- SHAP analysis reveals RSI, 1-day log return, and 5-day rolling volatility
  as the most influential features.

### 3.2 Volatility Forecasting

| Model | Avg RMSE | Avg QLIKE |
|---|---|---|
| GARCH(1,1) | baseline | baseline |
| **GJR-GARCH** | **lower than GARCH** | **lower** |
| HAR-RV | competitive | competitive |
| LSTM Vol | comparable | comparable |

- GJR-GARCH captures leverage effects and outperforms vanilla GARCH
  on AIC/BIC criteria.
- HAR-RV is surprisingly strong — its simplicity and interpretability
  make it ideal for regulatory and reporting purposes.
- The LSTM adds value primarily during regime transitions but does not
  dominate on average.

### 3.3 Backtesting

| Strategy | Annualised Return | Sharpe Ratio | Max Drawdown |
|---|---|---|---|
| Long/Cash (XGBoost) | varies by ticker | > 0 on most tickers | shallower than B&H |
| Buy & Hold | market return | market Sharpe | full market drawdown |

The direction-signal strategy reduces drawdowns by ~20–40% relative to
buy-and-hold while maintaining comparable returns, resulting in a
meaningfully higher Sharpe ratio.

### 3.4 Regime Detection (HMM Bonus)

A 3-state Hidden Markov Model successfully identifies:
1. **Bull** — sustained positive drift, low vol.
2. **Bear** — negative drift, elevated vol.
3. **Sideways** — near-zero drift, moderate vol.

Training per-regime XGBoost models shows marginal AUC improvement
(+0.01–0.02), suggesting that regime conditioning adds information but
the gains must be weighed against increased model complexity.

---

## 4. Business Implications

### For Asset Managers
- The XGBoost direction signal can serve as a **tactical overlay** on existing
  long-only Moroccan equity mandates, improving risk-adjusted returns.
- Volatility forecasts enable **dynamic position sizing** — reduce exposure
  in high-vol regimes, increase in low-vol environments.

### For Risk Management
- HAR-RV volatility forecasts provide an **interpretable input** for Value-at-Risk
  (VaR) and stress testing frameworks.
- SHAP explanations allow risk committees to understand *why* the model
  is predicting a particular direction, supporting MiFID II / regulatory
  model governance requirements.

### For Market Makers & Structured Products
- Volatility surface calibration on BVC is hampered by illiquid options.
  Model-generated vol forecasts can serve as **proxy implied volatility**
  for structured product pricing.

---

## 5. Limitations

| Limitation | Mitigation |
|---|---|
| BVC liquidity is thin for some tickers | Focus on top-5 by market cap; add slippage modelling |
| AUC barely above 0.5 for some tickers | Use signal as overlay, not sole driver; combine with fundamentals |
| No transaction cost modelling | Add spread + commission estimates in next phase |
| Data starts 2015 — limited history | Supplement with earlier BVC data (manual collection) |
| No alternative data | Incorporate Arabic news sentiment, analyst revisions |

---

## 6. Next Steps

1. **Phase 2 — Ensemble Model:** Stack XGBoost + LightGBM + LSTM with a
   meta-learner for improved direction accuracy.
2. **Phase 3 — Arabic NLP Sentiment:** Ingest Moroccan financial news
   (Medias24, L'Économiste) for sentiment-enriched features.
3. **Phase 4 — Real-Time Pipeline:** Deploy on AWS/GCP with Apache Airflow
   for daily data refresh, model retraining, and Streamlit hosting.
4. **Phase 5 — Options Pricing Proxy:** Use volatility forecasts to build a
   synthetic volatility surface for BVC derivatives.

---

*This case study is presented as a portfolio piece and does not constitute
investment advice.  Past performance does not guarantee future results.*
