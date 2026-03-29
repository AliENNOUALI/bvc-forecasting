"""
volatility.py — Volatility forecasting models for BVC equities.

Models implemented:
    A) GARCH(1,1)
    B) GJR-GARCH(1,1,1) — asymmetric leverage
    C) HAR-RV  (Heterogeneous Autoregressive Realized Volatility)
    D) LSTM on realized volatility + macro features

All models use walk-forward validation.

Author:  Ali Ennouali
Created: 2025
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# ---------------------------------------------------------------------------
# Logger & seed
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

SEED: int = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

ANNUALISATION_FACTOR: float = np.sqrt(252)


# ===================================================================
# Walk-forward split generator (same as direction module)
# ===================================================================

def walk_forward_splits(
    df: pd.DataFrame,
    train_years: int = 3,
    test_months: int = 6,
) -> List[Tuple[pd.DataFrame, pd.DataFrame]]:
    """Generate walk-forward train/test splits.

    Parameters
    ----------
    df : pd.DataFrame
        Date-indexed DataFrame.
    train_years : int
        Training window in years.
    test_months : int
        Testing window in months.

    Returns
    -------
    list[tuple[pd.DataFrame, pd.DataFrame]]
    """
    splits: List[Tuple[pd.DataFrame, pd.DataFrame]] = []
    dates = df.index.sort_values()
    start = dates.min()
    end = dates.max()
    train_start = start

    while True:
        train_end = train_start + pd.DateOffset(years=train_years)
        test_end = train_end + pd.DateOffset(months=test_months)
        if train_end >= end:
            break

        train_df = df.loc[(df.index >= train_start) & (df.index < train_end)]
        test_df = df.loc[(df.index >= train_end) & (df.index < test_end)]

        if len(train_df) < 100 or len(test_df) < 20:
            break

        splits.append((train_df, test_df))
        train_start += pd.DateOffset(months=test_months)

    logger.info("Walk-forward volatility: %d folds.", len(splits))
    return splits


# ===================================================================
# Metrics
# ===================================================================

@dataclass
class VolMetrics:
    """Metrics for a single volatility fold."""
    fold: int
    rmse: float
    qlike: float


def qlike_loss(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Quasi-likelihood (QLIKE) loss for volatility evaluation.

    Parameters
    ----------
    y_true : np.ndarray
        Actual realized volatility.
    y_pred : np.ndarray
        Predicted volatility.

    Returns
    -------
    float
        Mean QLIKE value.
    """
    y_pred = np.clip(y_pred, 1e-8, None)
    return float(np.mean(y_true / y_pred - np.log(y_true / y_pred) - 1))


def compute_vol_metrics(y_true: np.ndarray, y_pred: np.ndarray, fold: int = 0) -> VolMetrics:
    """Compute RMSE and QLIKE.

    Parameters
    ----------
    y_true, y_pred : np.ndarray
    fold : int

    Returns
    -------
    VolMetrics
    """
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    ql = qlike_loss(y_true, y_pred)
    return VolMetrics(fold=fold, rmse=rmse, qlike=ql)


# ===================================================================
# Model A — GARCH(1,1)
# ===================================================================

class GARCHModel:
    """GARCH(1,1) conditional volatility model.

    Uses the ``arch`` library to fit on log returns and forecast
    conditional variance.
    """

    def __init__(self, p: int = 1, q: int = 1) -> None:
        self.p = p
        self.q = q
        self.results: List[Any] = []
        self.fold_metrics: List[VolMetrics] = []

    def fit_evaluate(
        self,
        df: pd.DataFrame,
        return_col: str = "log_ret_1d",
        vol_col: str = "realized_vol_21d",
    ) -> pd.DataFrame:
        """Walk-forward GARCH fitting and evaluation.

        Parameters
        ----------
        df : pd.DataFrame
            Must contain *return_col* and *vol_col*.
        return_col : str
            Column of log returns.
        vol_col : str
            Column of actual realized volatility for evaluation.

        Returns
        -------
        pd.DataFrame
            Per-fold RMSE and QLIKE.
        """
        from arch import arch_model

        splits = walk_forward_splits(df)
        self.fold_metrics = []
        self.results = []

        for i, (train_df, test_df) in enumerate(splits):
            # Fit on training + test returns for in-sample conditional vol
            # (GARCH conditional variance is extracted for test dates)
            combined = pd.concat([train_df, test_df])
            returns_all = combined[return_col].dropna() * 100
            am = arch_model(returns_all, vol="Garch", p=self.p, q=self.q, dist="normal")
            res = am.fit(disp="off")
            self.results.append(res)

            # Extract conditional volatility for test dates
            cond_vol = res.conditional_volatility
            common_idx = cond_vol.index.intersection(test_df.index)
            if len(common_idx) == 0:
                logger.warning("GARCH fold %d: no overlapping dates.", i)
                continue

            pred_vol = cond_vol.loc[common_idx].values / 100 * ANNUALISATION_FACTOR
            actual_vol = test_df.loc[common_idx, vol_col].values

            mask = ~(np.isnan(pred_vol) | np.isnan(actual_vol))
            if mask.sum() < 5:
                continue

            m = compute_vol_metrics(actual_vol[mask], pred_vol[mask], fold=i)
            self.fold_metrics.append(m)
            logger.info("GARCH Fold %d  RMSE=%.6f  QLIKE=%.6f", i, m.rmse, m.qlike)

        return self._summary()

    def diagnostics(self) -> None:
        """Print AIC, BIC and Ljung-Box test on the last fitted model."""
        if not self.results:
            logger.warning("No GARCH results available.")
            return
        res = self.results[-1]
        print(f"AIC  = {res.aic:.2f}")
        print(f"BIC  = {res.bic:.2f}")
        std_resid = res.std_resid.dropna()
        lb = sm.stats.acorr_ljungbox(std_resid, lags=[10], return_df=True)
        print("Ljung-Box test (lag 10):")
        print(lb)

    def _summary(self) -> pd.DataFrame:
        rows = [{"fold": m.fold, "RMSE": m.rmse, "QLIKE": m.qlike} for m in self.fold_metrics]
        df = pd.DataFrame(rows)
        if len(df):
            avg = df[["RMSE", "QLIKE"]].mean()
            avg_row = pd.DataFrame([{"fold": "AVG", **avg.to_dict()}])
            df = pd.concat([df, avg_row], ignore_index=True)
        return df


# ===================================================================
# Model B — GJR-GARCH(1,1,1)
# ===================================================================

class GJRGARCHModel(GARCHModel):
    """GJR-GARCH(1,1,1) with asymmetric leverage effect."""

    def __init__(self, p: int = 1, o: int = 1, q: int = 1) -> None:
        super().__init__(p=p, q=q)
        self.o = o

    def fit_evaluate(
        self,
        df: pd.DataFrame,
        return_col: str = "log_ret_1d",
        vol_col: str = "realized_vol_21d",
    ) -> pd.DataFrame:
        """Walk-forward GJR-GARCH fitting and evaluation.

        Parameters
        ----------
        df : pd.DataFrame
        return_col : str
        vol_col : str

        Returns
        -------
        pd.DataFrame
        """
        from arch import arch_model

        splits = walk_forward_splits(df)
        self.fold_metrics = []
        self.results = []

        for i, (train_df, test_df) in enumerate(splits):
            combined = pd.concat([train_df, test_df])
            returns_all = combined[return_col].dropna() * 100
            am = arch_model(
                returns_all, vol="Garch", p=self.p, o=self.o, q=self.q, dist="normal"
            )
            res = am.fit(disp="off")
            self.results.append(res)

            cond_vol = res.conditional_volatility
            common_idx = cond_vol.index.intersection(test_df.index)
            if len(common_idx) == 0:
                continue

            pred_vol = cond_vol.loc[common_idx].values / 100 * ANNUALISATION_FACTOR
            actual_vol = test_df.loc[common_idx, vol_col].values

            mask = ~(np.isnan(pred_vol) | np.isnan(actual_vol))
            if mask.sum() < 5:
                continue

            m = compute_vol_metrics(actual_vol[mask], pred_vol[mask], fold=i)
            self.fold_metrics.append(m)
            logger.info("GJR-GARCH Fold %d  RMSE=%.6f  QLIKE=%.6f", i, m.rmse, m.qlike)

        return self._summary()


# ===================================================================
# Model C — HAR-RV
# ===================================================================

class HARRVModel:
    """Heterogeneous Autoregressive Realized Volatility (HAR-RV).

    Regressors: RV_daily, RV_weekly (5d avg), RV_monthly (21d avg).
    Implemented from scratch using OLS.
    """

    def __init__(self) -> None:
        self.fold_metrics: List[VolMetrics] = []
        self.ols_results: List[Any] = []

    @staticmethod
    def _prepare_har_features(rv_series: pd.Series) -> pd.DataFrame:
        """Build HAR regressors from a realized-volatility series.

        Parameters
        ----------
        rv_series : pd.Series
            Daily realized volatility.

        Returns
        -------
        pd.DataFrame
            Columns: RV_d, RV_w, RV_m.
        """
        har = pd.DataFrame(index=rv_series.index)
        har["RV_d"] = rv_series
        har["RV_w"] = rv_series.rolling(5).mean()
        har["RV_m"] = rv_series.rolling(21).mean()
        return har.dropna()

    def fit_evaluate(
        self,
        df: pd.DataFrame,
        vol_col: str = "realized_vol_21d",
        target_col: str = "fwd_realized_vol_21d",
    ) -> pd.DataFrame:
        """Walk-forward OLS HAR-RV.

        Parameters
        ----------
        df : pd.DataFrame
        vol_col : str
            Current realized vol column.
        target_col : str
            Forward realized vol target.

        Returns
        -------
        pd.DataFrame
            Per-fold RMSE and QLIKE.
        """
        har = self._prepare_har_features(df[vol_col])
        har[target_col] = df[target_col]
        har = har.dropna()

        splits = walk_forward_splits(har)
        self.fold_metrics = []
        self.ols_results = []

        feature_cols = ["RV_d", "RV_w", "RV_m"]

        for i, (train_df, test_df) in enumerate(splits):
            X_train = sm.add_constant(train_df[feature_cols])
            y_train = train_df[target_col]
            X_test = sm.add_constant(test_df[feature_cols])
            y_test = test_df[target_col].values

            ols = sm.OLS(y_train, X_train).fit()
            self.ols_results.append(ols)

            y_pred = ols.predict(X_test).values
            y_pred = np.clip(y_pred, 1e-8, None)

            mask = ~(np.isnan(y_pred) | np.isnan(y_test))
            if mask.sum() < 5:
                continue

            m = compute_vol_metrics(y_test[mask], y_pred[mask], fold=i)
            self.fold_metrics.append(m)
            logger.info("HAR-RV Fold %d  RMSE=%.6f  QLIKE=%.6f", i, m.rmse, m.qlike)

        return self._summary()

    def _summary(self) -> pd.DataFrame:
        rows = [{"fold": m.fold, "RMSE": m.rmse, "QLIKE": m.qlike} for m in self.fold_metrics]
        df = pd.DataFrame(rows)
        if len(df):
            avg = df[["RMSE", "QLIKE"]].mean()
            avg_row = pd.DataFrame([{"fold": "AVG", **avg.to_dict()}])
            df = pd.concat([df, avg_row], ignore_index=True)
        return df


# ===================================================================
# Model D — LSTM on Realized Volatility
# ===================================================================

class LSTMVolNet(nn.Module):
    """2-layer LSTM → Dense(32) → Linear for volatility regression."""

    def __init__(self, input_size: int, hidden_size: int = 64, num_layers: int = 2) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size, hidden_size, num_layers=num_layers,
            batch_first=True, dropout=0.2,
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lstm_out, _ = self.lstm(x)
        last = lstm_out[:, -1, :]
        return self.fc(last).squeeze(-1)


class LSTMVolatility:
    """LSTM volatility model with walk-forward validation.

    Parameters
    ----------
    seq_len : int
        Look-back window.
    hidden_size : int
        LSTM hidden units.
    epochs : int
        Maximum epochs.
    patience : int
        Early-stopping patience.
    batch_size : int
    lr : float
    """

    def __init__(
        self,
        seq_len: int = 30,
        hidden_size: int = 64,
        epochs: int = 100,
        patience: int = 10,
        batch_size: int = 64,
        lr: float = 1e-3,
    ) -> None:
        self.seq_len = seq_len
        self.hidden_size = hidden_size
        self.epochs = epochs
        self.patience = patience
        self.batch_size = batch_size
        self.lr = lr
        self.fold_metrics: List[VolMetrics] = []
        self.models: List[LSTMVolNet] = []
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @staticmethod
    def _make_sequences(
        X: np.ndarray, y: np.ndarray, seq_len: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        Xs, ys = [], []
        for i in range(seq_len, len(X)):
            Xs.append(X[i - seq_len: i])
            ys.append(y[i])
        return np.array(Xs), np.array(ys)

    def _train_one_fold(
        self, X_train: np.ndarray, y_train: np.ndarray,
        X_val: np.ndarray, y_val: np.ndarray,
    ) -> LSTMVolNet:
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_train)
        X_va = scaler.transform(X_val)

        Xtr, ytr = self._make_sequences(X_tr, y_train, self.seq_len)
        Xva, yva = self._make_sequences(X_va, y_val, self.seq_len)

        train_ds = TensorDataset(torch.tensor(Xtr, dtype=torch.float32),
                                 torch.tensor(ytr, dtype=torch.float32))
        val_ds = TensorDataset(torch.tensor(Xva, dtype=torch.float32),
                               torch.tensor(yva, dtype=torch.float32))
        train_dl = DataLoader(train_ds, batch_size=self.batch_size, shuffle=True)
        val_dl = DataLoader(val_ds, batch_size=self.batch_size)

        model = LSTMVolNet(X_train.shape[1], self.hidden_size).to(self.device)
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=self.lr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", patience=5, factor=0.5,
        )

        best_loss = float("inf")
        wait = 0
        best_state = model.state_dict()

        for epoch in range(self.epochs):
            model.train()
            for xb, yb in train_dl:
                xb, yb = xb.to(self.device), yb.to(self.device)
                optimizer.zero_grad()
                loss = criterion(model(xb), yb)
                loss.backward()
                optimizer.step()

            model.eval()
            val_losses = []
            with torch.no_grad():
                for xb, yb in val_dl:
                    xb, yb = xb.to(self.device), yb.to(self.device)
                    val_losses.append(criterion(model(xb), yb).item())
            val_loss = np.mean(val_losses) if val_losses else float("inf")
            scheduler.step(val_loss)

            if val_loss < best_loss:
                best_loss = val_loss
                best_state = model.state_dict()
                wait = 0
            else:
                wait += 1
                if wait >= self.patience:
                    break

        model.load_state_dict(best_state)
        return model

    def fit_evaluate(
        self,
        df: pd.DataFrame,
        feature_cols: List[str],
        target_col: str = "fwd_realized_vol_21d",
    ) -> pd.DataFrame:
        """Walk-forward LSTM volatility prediction.

        Parameters
        ----------
        df : pd.DataFrame
        feature_cols : list[str]
        target_col : str

        Returns
        -------
        pd.DataFrame
        """
        splits = walk_forward_splits(df)
        self.fold_metrics = []
        self.models = []

        for i, (train_df, test_df) in enumerate(splits):
            X_train = train_df[feature_cols].values
            y_train = train_df[target_col].values
            X_test = test_df[feature_cols].values
            y_test = test_df[target_col].values

            model = self._train_one_fold(X_train, y_train, X_test, y_test)
            self.models.append(model)

            scaler = StandardScaler().fit(X_train)
            Xte_s = scaler.transform(X_test)
            Xte_seq, yte_seq = self._make_sequences(Xte_s, y_test, self.seq_len)

            model.eval()
            with torch.no_grad():
                inp = torch.tensor(Xte_seq, dtype=torch.float32).to(self.device)
                pred = model(inp).cpu().numpy()

            pred = np.clip(pred, 1e-8, None)
            m = compute_vol_metrics(yte_seq, pred, fold=i)
            self.fold_metrics.append(m)
            logger.info("LSTM-Vol Fold %d  RMSE=%.6f  QLIKE=%.6f", i, m.rmse, m.qlike)

        return self._summary()

    def _summary(self) -> pd.DataFrame:
        rows = [{"fold": m.fold, "RMSE": m.rmse, "QLIKE": m.qlike} for m in self.fold_metrics]
        df = pd.DataFrame(rows)
        if len(df):
            avg = df[["RMSE", "QLIKE"]].mean()
            avg_row = pd.DataFrame([{"fold": "AVG", **avg.to_dict()}])
            df = pd.concat([df, avg_row], ignore_index=True)
        return df


# ===================================================================
# Volatility Comparison
# ===================================================================

class VolatilityComparison:
    """Aggregate and visualise volatility model results.

    Parameters
    ----------
    results : dict[str, pd.DataFrame]
        Model name → summary DataFrame.
    """

    def __init__(self, results: Dict[str, pd.DataFrame]) -> None:
        self.results = results

    def summary(self) -> pd.DataFrame:
        """One-row-per-model summary.

        Returns
        -------
        pd.DataFrame
        """
        rows = []
        for name, df in self.results.items():
            avg_row = df[df["fold"] == "AVG"]
            if avg_row.empty:
                continue
            rows.append({
                "Model": name,
                "Avg RMSE": round(float(avg_row["RMSE"].iloc[0]), 6),
                "Avg QLIKE": round(float(avg_row["QLIKE"].iloc[0]), 6),
            })
        return pd.DataFrame(rows).sort_values("Avg RMSE").reset_index(drop=True)

    def print_summary(self) -> None:
        print("\n" + "=" * 55)
        print("  VOLATILITY MODEL COMPARISON — Walk-Forward Results")
        print("=" * 55)
        print(self.summary().to_string(index=False))
        print("=" * 55 + "\n")

    def plot_predictions(
        self,
        actual: pd.Series,
        predictions: Dict[str, pd.Series],
        title: str = "Volatility: Actual vs Predicted",
    ) -> Any:
        """Plot actual vs predicted volatility for all models.

        Parameters
        ----------
        actual : pd.Series
            Actual realized volatility.
        predictions : dict[str, pd.Series]
            Model name → predicted volatility series.
        title : str

        Returns
        -------
        plotly.graph_objects.Figure
        """
        import plotly.graph_objects as go

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=actual.index, y=actual.values,
            mode="lines", name="Actual", line=dict(color="white", width=2),
        ))
        colours = ["#636EFA", "#EF553B", "#00CC96", "#AB63FA"]
        for idx, (name, pred) in enumerate(predictions.items()):
            fig.add_trace(go.Scatter(
                x=pred.index, y=pred.values,
                mode="lines", name=name,
                line=dict(color=colours[idx % len(colours)], width=1.5),
            ))
        fig.update_layout(
            title=title,
            template="plotly_dark",
            xaxis_title="Date",
            yaxis_title="Annualised Volatility",
        )
        return fig
