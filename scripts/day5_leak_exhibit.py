"""Day 5 add-on: QUANTIFY the normalization leak (dev-side, illustrative).

Day 4 found the tutorial's 'beautiful RMSE' never appears when the min-max
scaler is fit honestly on the training slice. This script measures the sin
directly: same architecture, same training windows (2010-18), same
validation span (2019-22) — the only difference is the scaler:
  honest: fit on inner-train only (what PREREG pins)
  leaky : fit on train+validation (what the classic notebook does)
Reported per ticker: validation RMSE honest vs leaky vs the naive lag.
"""

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hindsight.data import TICKERS, load_all, split_dev_oos
from hindsight.lstm import (WINDOW, PriceLSTM, fit_scaler, make_windows,
                            train_lstm, predict_next_close, exhibit_metrics,
                            _scale)
import numpy as np
import torch
from torch import nn

INNER_SPLIT = pd.Timestamp("2019-01-01")


def train_with_scaler(train_close, scaler, seed=42, epochs=20):
    """Same loop as lstm.train_lstm but with an EXTERNALLY supplied scaler
    (the leak is in the scaler, not the training windows)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    X, y = make_windows(_scale(train_close.to_numpy(), scaler))
    model = PriceLSTM()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y)
    order_rng = np.random.default_rng(seed)
    model.train()
    for _ in range(epochs):
        order = order_rng.permutation(len(Xt))
        for s in range(0, len(order), 32):
            idx = order[s:s + 32]
            opt.zero_grad()
            loss_fn(model(Xt[idx]), yt[idx]).backward()
            opt.step()
    model.eval()
    return model


frames, _ = load_all()
out = {}
for t in TICKERS:
    dev, _oos = split_dev_oos(frames[t])
    close = dev.set_index("Date").Close
    inner_train = close[close.index < INNER_SPLIT]
    val_start_pos = len(inner_train)

    honest_scaler = fit_scaler(inner_train)
    leaky_scaler = fit_scaler(close)              # <- the notebook sin
    m_honest = train_with_scaler(inner_train, honest_scaler)
    m_leaky = train_with_scaler(inner_train, leaky_scaler)

    cut = close.index[val_start_pos + WINDOW]
    ex_h = exhibit_metrics(
        predict_next_close(m_honest, honest_scaler, close).loc[cut:], close)
    ex_l = exhibit_metrics(
        predict_next_close(m_leaky, leaky_scaler, close).loc[cut:], close)
    out[t] = {"rmse_honest": ex_h["rmse_lstm"], "rmse_leaky": ex_l["rmse_lstm"],
              "rmse_naive_lag": ex_h["rmse_naive_lag"],
              "honest_vs_leaky_ratio": ex_h["rmse_lstm"] / ex_l["rmse_lstm"]}
    print(f"{t}: RMSE honest {ex_h['rmse_lstm']:.2f} | leaky {ex_l['rmse_lstm']:.2f} "
          f"| naive {ex_h['rmse_naive_lag']:.2f} | inflation x{out[t]['honest_vs_leaky_ratio']:.1f}",
          flush=True)

(ROOT / "reports" / "day5_leak_exhibit.json").write_text(json.dumps(out, indent=2))
print("saved -> reports/day5_leak_exhibit.json")
