"""The trap exhibit's subject — PREREGISTRATION.md §5, the clichéd
LSTM-on-closing-prices, built EXACTLY as pinned so no strawman is possible:

  single-layer LSTM(hidden=64) -> Linear(1); input = previous 60 adjusted
  closes, min-max scaled with the scaler fit on the TRAINING slice only;
  target = next-day close (same scaling); MSE; Adam lr 1e-3, batch 32,
  20 epochs; seeds fixed; trained per ticker; inference with frozen weights.

Device is CPU on purpose: MPS/GPU kernels are not bit-deterministic, and
the protocol promised seeded reproducibility.

This module never touches the dev/OOS boundary — callers decide what slice
to train and predict on (the Day-4 script uses dev-internal splits; the
Day-6 runner, and only it, will load frozen weights against the sealed OOS).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import nn

WINDOW = 60
HIDDEN = 64
EPOCHS = 20
BATCH = 32
LR = 1e-3
SEED = 42


class PriceLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=HIDDEN, batch_first=True)
        self.head = nn.Linear(HIDDEN, 1)

    def forward(self, x):                      # x: (B, WINDOW, 1)
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


def fit_scaler(train_close: pd.Series) -> tuple[float, float]:
    """Min-max bounds from the TRAINING slice only — the classic leak this
    project refuses to commit is fitting these on the full series."""
    lo, hi = float(train_close.min()), float(train_close.max())
    if hi <= lo:
        raise ValueError("degenerate price range")
    return lo, hi


def _scale(x: np.ndarray, scaler: tuple[float, float]) -> np.ndarray:
    lo, hi = scaler
    return (x - lo) / (hi - lo)


def _unscale(x: np.ndarray, scaler: tuple[float, float]) -> np.ndarray:
    lo, hi = scaler
    return x * (hi - lo) + lo


def make_windows(scaled: np.ndarray, window: int = WINDOW
                 ) -> tuple[np.ndarray, np.ndarray]:
    """X[i] = scaled[i : i+window], y[i] = scaled[i+window]."""
    if len(scaled) <= window:
        raise ValueError("series shorter than window")
    X = np.stack([scaled[i:i + window] for i in range(len(scaled) - window)])
    y = scaled[window:]
    return X[..., None].astype(np.float32), y.astype(np.float32)


def train_lstm(train_close: pd.Series, epochs: int = EPOCHS,
               seed: int = SEED) -> tuple[PriceLSTM, tuple[float, float]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    scaler = fit_scaler(train_close)
    X, y = make_windows(_scale(train_close.to_numpy(), scaler))
    model = PriceLSTM()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.MSELoss()
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y)
    order_rng = np.random.default_rng(seed)
    model.train()
    for _ in range(epochs):
        order = order_rng.permutation(len(Xt))
        for s in range(0, len(order), BATCH):
            idx = order[s:s + BATCH]
            opt.zero_grad()
            loss = loss_fn(model(Xt[idx]), yt[idx])
            loss.backward()
            opt.step()
    model.eval()
    return model, scaler


def predict_next_close(model: PriceLSTM, scaler: tuple[float, float],
                       close: pd.Series) -> pd.Series:
    """pred_{t+1} indexed at decision day t (the window ends at t).

    Frozen weights, no refitting, scaler constants from training — so a
    prediction at t depends only on closes ≤ t (tested mechanically)."""
    scaled = _scale(close.to_numpy(), scaler)
    X, _ = make_windows(scaled)
    with torch.no_grad():
        out = model(torch.from_numpy(X)).numpy()
    preds = _unscale(out, scaler)
    idx = close.index[WINDOW - 1: len(close) - 1]     # decision days t
    return pd.Series(preds[: len(idx)], index=idx, dtype=float)


def positions_from_predictions(pred: pd.Series, close: pd.Series) -> pd.Series:
    """PREREG §5 trading rule: p_t = 1 iff pred_{t+1} > C_t; rows before
    the first prediction are flat."""
    p = (pred > close.reindex(pred.index)).astype(int)
    return p.reindex(close.index, fill_value=0)


def exhibit_metrics(pred: pd.Series, close: pd.Series) -> dict:
    """PREREG §5 (a)+(b): RMSE vs the naive predictor, lag-alignment MAEs,
    and predicted-vs-realized correlation in RETURN space."""
    c_t = close.reindex(pred.index)                       # today's close
    c_next = close.shift(-1).reindex(pred.index)          # the target C_{t+1}
    ok = c_next.notna()
    pred, c_t, c_next = pred[ok], c_t[ok], c_next[ok]
    rmse = lambda a, b: float(np.sqrt(((a - b) ** 2).mean()))
    pred_ret = pred / c_t - 1.0
    real_ret = c_next / c_t - 1.0
    return {
        "rmse_lstm": rmse(pred, c_next),
        "rmse_naive_lag": rmse(c_t, c_next),              # pred_{t+1} = C_t
        "mae_pred_vs_today": float((pred - c_t).abs().mean()),
        "mae_pred_vs_target": float((pred - c_next).abs().mean()),
        "corr_pred_vs_realized_return": float(pred_ret.corr(real_ret)),
        "n": int(len(pred)),
    }
