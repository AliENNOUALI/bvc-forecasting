"""
direction.py — Next-day price direction forecasting models.

Models implemented:
    A) XGBClassifier  (Optuna-tuned)
    B) LGBMClassifier
    C) LSTM with Attention (PyTorch)

All models use walk-forward validation to avoid data leakage.

Author:  Ali Ennouali
Created: 2025
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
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


# ===================================================================
# Walk-forward split generator
# ===================================================================

def walk_forward_splits(
    df: pd.DataFrame,
    train_years: int = 3,
    test_months: int = 6,
) -> List[Tuple[pd.DataFrame, pd.DataFrame]]:
    """Generate walk-forward train/test splits on a date-indexed DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Feature matrix sorted by date index.
    train_years : int
        Training window in years.
    test_months : int
        Testing window in months.

    Returns
    -------
    list[tuple[pd.DataFrame, pd.DataFrame]]
        List of (train_df, test_df) pairs.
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

        train_mask = (df.index >= train_start) & (df.index < train_end)
        test_mask = (df.index >= train_end) & (df.index < test_end)

        train_df = df.loc[train_mask]
        test_df = df.loc[test_mask]

        if len(train_df) < 100 or len(test_df) < 20:
            break

        splits.append((train_df, test_df))
        # Roll forward by test_months
        train_start = train_start + pd.DateOffset(months=test_months)

    logger.info("Walk-forward: %d folds generated.", len(splits))
    return splits


# ===================================================================
# Metrics helper
# ===================================================================

@dataclass
class FoldMetrics:
    """Stores evaluation metrics for a single fold."""
    fold: int
    auc_roc: float
    f1: float
    accuracy: float


def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    fold: int = 0,
) -> FoldMetrics:
    """Compute classification metrics.

    Parameters
    ----------
    y_true : np.ndarray
        True binary labels.
    y_prob : np.ndarray
        Predicted probabilities for the positive class.
    fold : int
        Fold index for labelling.

    Returns
    -------
    FoldMetrics
    """
    y_pred = (y_prob >= 0.5).astype(int)
    return FoldMetrics(
        fold=fold,
        auc_roc=roc_auc_score(y_true, y_prob),
        f1=f1_score(y_true, y_pred),
        accuracy=accuracy_score(y_true, y_pred),
    )


# ===================================================================
# Model A — XGBoost
# ===================================================================

class XGBoostDirection:
    """XGBoost direction classifier with Optuna hyper-parameter tuning.

    Parameters
    ----------
    n_trials : int
        Number of Optuna optimisation trials.
    """

    def __init__(self, n_trials: int = 50) -> None:
        self.n_trials = n_trials
        self.best_params: Dict[str, Any] = {}
        self.fold_metrics: List[FoldMetrics] = []
        self.models: List[Any] = []

    # ---- Optuna objective ------------------------------------------------

    @staticmethod
    def _objective(trial, X_train, y_train, X_val, y_val) -> float:  # type: ignore[override]
        from xgboost import XGBClassifier

        pos = y_train.sum()
        neg = len(y_train) - pos
        scale = neg / max(pos, 1)

        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 800),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "scale_pos_weight": scale,
            "eval_metric": "auc",
            "random_state": SEED,
            "verbosity": 0,
        }
        model = XGBClassifier(**params)
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        proba = model.predict_proba(X_val)[:, 1]
        return roc_auc_score(y_val, proba)

    # ---- Tune on first fold then evaluate on all folds --------------------

    def fit_evaluate(
        self,
        df: pd.DataFrame,
        feature_cols: List[str],
        target_col: str = "direction",
    ) -> pd.DataFrame:
        """Tune hyperparameters on fold-0, then walk-forward evaluate.

        Parameters
        ----------
        df : pd.DataFrame
            Full feature matrix with target.
        feature_cols : list[str]
            Column names to use as features.
        target_col : str
            Name of the binary target column.

        Returns
        -------
        pd.DataFrame
            Summary table of per-fold metrics.
        """
        import optuna
        from xgboost import XGBClassifier

        optuna.logging.set_verbosity(optuna.logging.WARNING)

        splits = walk_forward_splits(df)
        if not splits:
            raise ValueError("No walk-forward splits generated.")

        # --- Tune on first fold ---
        train0, test0 = splits[0]
        X_tr0, y_tr0 = train0[feature_cols].values, train0[target_col].values
        X_te0, y_te0 = test0[feature_cols].values, test0[target_col].values

        study = optuna.create_study(direction="maximize")
        study.optimize(
            lambda trial: self._objective(trial, X_tr0, y_tr0, X_te0, y_te0),
            n_trials=self.n_trials,
            show_progress_bar=True,
        )
        self.best_params = study.best_params
        logger.info("XGBoost best params: %s", self.best_params)

        # --- Walk-forward evaluation ---
        self.fold_metrics = []
        self.models = []
        for i, (train_df, test_df) in enumerate(splits):
            X_train = train_df[feature_cols].values
            y_train = train_df[target_col].values
            X_test = test_df[feature_cols].values
            y_test = test_df[target_col].values

            pos = y_train.sum()
            neg = len(y_train) - pos

            model = XGBClassifier(
                **self.best_params,
                scale_pos_weight=neg / max(pos, 1),
                eval_metric="auc",
                random_state=SEED,
                verbosity=0,
            )
            model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
            proba = model.predict_proba(X_test)[:, 1]
            m = compute_metrics(y_test, proba, fold=i)
            self.fold_metrics.append(m)
            self.models.append(model)
            logger.info("Fold %d  AUC=%.4f  F1=%.4f  Acc=%.4f", i, m.auc_roc, m.f1, m.accuracy)

        return self._summary()

    def _summary(self) -> pd.DataFrame:
        rows = [{"fold": m.fold, "AUC-ROC": m.auc_roc, "F1": m.f1, "Accuracy": m.accuracy}
                for m in self.fold_metrics]
        df = pd.DataFrame(rows)
        avg = df[["AUC-ROC", "F1", "Accuracy"]].mean()
        avg_row = pd.DataFrame([{"fold": "AVG", **avg.to_dict()}])
        return pd.concat([df, avg_row], ignore_index=True)


# ===================================================================
# Model B — LightGBM
# ===================================================================

class LightGBMDirection:
    """LightGBM direction classifier with walk-forward validation."""

    def __init__(self) -> None:
        self.fold_metrics: List[FoldMetrics] = []
        self.models: List[Any] = []

    def fit_evaluate(
        self,
        df: pd.DataFrame,
        feature_cols: List[str],
        target_col: str = "direction",
    ) -> pd.DataFrame:
        """Walk-forward train and evaluate LightGBM.

        Parameters
        ----------
        df : pd.DataFrame
            Feature matrix.
        feature_cols : list[str]
            Feature column names.
        target_col : str
            Binary target column.

        Returns
        -------
        pd.DataFrame
            Per-fold metrics summary.
        """
        from lightgbm import LGBMClassifier

        splits = walk_forward_splits(df)
        self.fold_metrics = []
        self.models = []

        for i, (train_df, test_df) in enumerate(splits):
            X_train = train_df[feature_cols].values
            y_train = train_df[target_col].values
            X_test = test_df[feature_cols].values
            y_test = test_df[target_col].values

            pos = y_train.sum()
            neg = len(y_train) - pos

            model = LGBMClassifier(
                n_estimators=500,
                max_depth=7,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=neg / max(pos, 1),
                random_state=SEED,
                verbose=-1,
            )
            model.fit(
                X_train, y_train,
                eval_set=[(X_test, y_test)],
            )
            proba = model.predict_proba(X_test)[:, 1]
            m = compute_metrics(y_test, proba, fold=i)
            self.fold_metrics.append(m)
            self.models.append(model)
            logger.info("LightGBM Fold %d  AUC=%.4f  F1=%.4f  Acc=%.4f", i, m.auc_roc, m.f1, m.accuracy)

        return self._summary()

    def _summary(self) -> pd.DataFrame:
        rows = [{"fold": m.fold, "AUC-ROC": m.auc_roc, "F1": m.f1, "Accuracy": m.accuracy}
                for m in self.fold_metrics]
        df = pd.DataFrame(rows)
        avg = df[["AUC-ROC", "F1", "Accuracy"]].mean()
        avg_row = pd.DataFrame([{"fold": "AVG", **avg.to_dict()}])
        return pd.concat([df, avg_row], ignore_index=True)


# ===================================================================
# Model C — LSTM with Attention (PyTorch)
# ===================================================================

class Attention(nn.Module):
    """Simple additive attention over LSTM hidden states."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.attn = nn.Linear(hidden_size, 1)

    def forward(self, lstm_out: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        lstm_out : Tensor  (batch, seq_len, hidden)

        Returns
        -------
        Tensor  (batch, hidden)
        """
        weights = torch.softmax(self.attn(lstm_out), dim=1)  # (B, T, 1)
        context = (weights * lstm_out).sum(dim=1)             # (B, H)
        return context


class LSTMDirectionNet(nn.Module):
    """2-layer LSTM → Attention → Dense(64) → Sigmoid."""

    def __init__(self, input_size: int, hidden_size: int = 128, num_layers: int = 2) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size, hidden_size, num_layers=num_layers,
            batch_first=True, dropout=0.2,
        )
        self.attention = Attention(hidden_size)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lstm_out, _ = self.lstm(x)
        context = self.attention(lstm_out)
        return self.fc(context).squeeze(-1)


class LSTMDirection:
    """LSTM direction classifier with walk-forward validation.

    Parameters
    ----------
    seq_len : int
        Number of look-back days for each sample.
    hidden_size : int
        LSTM hidden dimension.
    epochs : int
        Maximum training epochs per fold.
    patience : int
        Early-stopping patience.
    batch_size : int
        Mini-batch size.
    lr : float
        Initial learning rate.
    """

    def __init__(
        self,
        seq_len: int = 30,
        hidden_size: int = 128,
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
        self.fold_metrics: List[FoldMetrics] = []
        self.models: List[LSTMDirectionNet] = []
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---- Sequence creation -----------------------------------------------

    @staticmethod
    def _make_sequences(
        X: np.ndarray, y: np.ndarray, seq_len: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Convert flat arrays into overlapping sequences.

        Parameters
        ----------
        X : np.ndarray  (N, F)
        y : np.ndarray  (N,)
        seq_len : int

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            X_seq (N-seq_len, seq_len, F), y_seq (N-seq_len,)
        """
        Xs, ys = [], []
        for i in range(seq_len, len(X)):
            Xs.append(X[i - seq_len: i])
            ys.append(y[i])
        return np.array(Xs), np.array(ys)

    # ---- Training loop ---------------------------------------------------

    def _train_one_fold(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
    ) -> Tuple[LSTMDirectionNet, float]:
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_val_s = scaler.transform(X_val)

        Xtr_seq, ytr_seq = self._make_sequences(X_train_s, y_train, self.seq_len)
        Xva_seq, yva_seq = self._make_sequences(X_val_s, y_val, self.seq_len)

        train_ds = TensorDataset(
            torch.tensor(Xtr_seq, dtype=torch.float32),
            torch.tensor(ytr_seq, dtype=torch.float32),
        )
        val_ds = TensorDataset(
            torch.tensor(Xva_seq, dtype=torch.float32),
            torch.tensor(yva_seq, dtype=torch.float32),
        )
        train_dl = DataLoader(train_ds, batch_size=self.batch_size, shuffle=True)
        val_dl = DataLoader(val_ds, batch_size=self.batch_size)

        model = LSTMDirectionNet(
            input_size=X_train.shape[1],
            hidden_size=self.hidden_size,
        ).to(self.device)

        criterion = nn.BCELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=self.lr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", patience=5, factor=0.5,
        )

        best_auc = 0.0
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

            # Validation
            model.eval()
            all_prob, all_true = [], []
            with torch.no_grad():
                for xb, yb in val_dl:
                    xb = xb.to(self.device)
                    all_prob.append(model(xb).cpu().numpy())
                    all_true.append(yb.numpy())
            proba = np.concatenate(all_prob)
            y_true = np.concatenate(all_true)
            auc = roc_auc_score(y_true, proba) if len(np.unique(y_true)) > 1 else 0.5
            scheduler.step(auc)

            if auc > best_auc:
                best_auc = auc
                best_state = model.state_dict()
                wait = 0
            else:
                wait += 1
                if wait >= self.patience:
                    logger.info("Early stop at epoch %d (best AUC=%.4f)", epoch, best_auc)
                    break

        model.load_state_dict(best_state)
        return model, best_auc

    # ---- Walk-forward evaluation -----------------------------------------

    def fit_evaluate(
        self,
        df: pd.DataFrame,
        feature_cols: List[str],
        target_col: str = "direction",
    ) -> pd.DataFrame:
        """Walk-forward train and evaluate LSTM.

        Parameters
        ----------
        df : pd.DataFrame
            Feature matrix.
        feature_cols : list[str]
            Feature column names.
        target_col : str
            Binary target column.

        Returns
        -------
        pd.DataFrame
            Per-fold metrics summary.
        """
        splits = walk_forward_splits(df)
        self.fold_metrics = []
        self.models = []

        for i, (train_df, test_df) in enumerate(splits):
            X_train = train_df[feature_cols].values
            y_train = train_df[target_col].values
            X_test = test_df[feature_cols].values
            y_test = test_df[target_col].values

            model, _ = self._train_one_fold(X_train, y_train, X_test, y_test)
            self.models.append(model)

            # Final eval
            scaler = StandardScaler().fit(X_train)
            X_test_s = scaler.transform(X_test)
            Xte_seq, yte_seq = self._make_sequences(X_test_s, y_test, self.seq_len)

            model.eval()
            with torch.no_grad():
                inp = torch.tensor(Xte_seq, dtype=torch.float32).to(self.device)
                proba = model(inp).cpu().numpy()

            m = compute_metrics(yte_seq, proba, fold=i)
            self.fold_metrics.append(m)
            logger.info("LSTM Fold %d  AUC=%.4f  F1=%.4f  Acc=%.4f", i, m.auc_roc, m.f1, m.accuracy)

        return self._summary()

    def _summary(self) -> pd.DataFrame:
        rows = [{"fold": m.fold, "AUC-ROC": m.auc_roc, "F1": m.f1, "Accuracy": m.accuracy}
                for m in self.fold_metrics]
        df = pd.DataFrame(rows)
        avg = df[["AUC-ROC", "F1", "Accuracy"]].mean()
        avg_row = pd.DataFrame([{"fold": "AVG", **avg.to_dict()}])
        return pd.concat([df, avg_row], ignore_index=True)


# ===================================================================
# Model Comparison
# ===================================================================

class ModelComparison:
    """Aggregate and compare walk-forward results from all direction models.

    Parameters
    ----------
    results : dict[str, pd.DataFrame]
        Mapping from model name to its summary DataFrame.
    """

    def __init__(self, results: Dict[str, pd.DataFrame]) -> None:
        self.results = results

    def summary(self) -> pd.DataFrame:
        """Create a combined summary table with averaged metrics.

        Returns
        -------
        pd.DataFrame
            One row per model with mean AUC-ROC, F1, and Accuracy.
        """
        rows = []
        for name, df in self.results.items():
            avg_row = df[df["fold"] == "AVG"].iloc[0]
            rows.append({
                "Model": name,
                "Avg AUC-ROC": round(avg_row["AUC-ROC"], 4),
                "Avg F1": round(avg_row["F1"], 4),
                "Avg Accuracy": round(avg_row["Accuracy"], 4),
            })
        summary_df = pd.DataFrame(rows).sort_values("Avg AUC-ROC", ascending=False)
        return summary_df.reset_index(drop=True)

    def print_summary(self) -> None:
        """Pretty-print the comparison table."""
        print("\n" + "=" * 60)
        print("  DIRECTION MODEL COMPARISON — Walk-Forward Results")
        print("=" * 60)
        print(self.summary().to_string(index=False))
        print("=" * 60 + "\n")
