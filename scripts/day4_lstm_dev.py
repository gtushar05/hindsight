"""Day 4: the LSTM trap exhibit — DEV-SIDE ONLY. The sealed OOS window is
not touched; Day 6 will run the weights frozen here exactly once.

Two phases per ticker:
  A) inner purged split INSIDE dev (train 2010→2018, purge 60 days,
     validate 2019→2022): the exhibit preview — RMSE vs naive,
     lag-alignment, return-space correlation, and the traded comparison
     (LSTM rule vs persistence vs buy-and-hold, paired at 10 bps).
  B) train the FINAL per-ticker model on the FULL dev window (per §5) and
     freeze weights + scaler + sha256 to models/ for the Day-6 one-shot.
"""

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hindsight.data import TICKERS, load_all, split_dev_oos
from hindsight.engine import backtest, portfolio_net
from hindsight.metrics import sharpe
from hindsight.bootstrap import paired_delta
from hindsight.lstm import (WINDOW, train_lstm, predict_next_close,
                            positions_from_predictions, exhibit_metrics)
from hindsight import strategies as S

INNER_SPLIT = pd.Timestamp("2019-01-01")
frames, _ = load_all()
report = {"inner_split": str(INNER_SPLIT.date()), "purge": WINDOW,
          "tickers": {}, "traded": {}}
nets = {"lstm": {}, "persistence": {}, "buy_and_hold": {}}
(ROOT / "models").mkdir(exist_ok=True)

for t in TICKERS:
    dev, _oos_unused = split_dev_oos(frames[t])
    close = dev.set_index("Date").Close
    inner_train = close[close.index < INNER_SPLIT]
    # purge: validation predictions may not use windows overlapping training
    val_start_pos = len(inner_train)
    # Phase A — inner exhibit
    model, scaler = train_lstm(inner_train)
    # predict over the whole dev series, then keep only decision days whose
    # 60-day window starts AFTER training ends (the purge)
    pred_all = predict_next_close(model, scaler, close)
    # keep only decision days whose full 60-day window lies in validation
    pred_val = pred_all[pred_all.index >= close.index[val_start_pos + WINDOW]]
    ex = exhibit_metrics(pred_val, close)
    report["tickers"][t] = ex
    print(f"{t}: RMSE lstm {ex['rmse_lstm']:.3f} vs naive {ex['rmse_naive_lag']:.3f} | "
          f"MAE→today {ex['mae_pred_vs_today']:.3f} vs →target {ex['mae_pred_vs_target']:.3f} | "
          f"ret-corr {ex['corr_pred_vs_realized_return']:+.3f}", flush=True)
    # traded comparison on the same validation span
    val_close = close[close.index >= close.index[val_start_pos]]
    p_lstm = positions_from_predictions(pred_val, val_close)
    nets["lstm"][t] = backtest(val_close, p_lstm, 10)["net"]
    nets["persistence"][t] = backtest(val_close, S.persistence(val_close), 10)["net"]
    nets["buy_and_hold"][t] = backtest(val_close, S.buy_and_hold(val_close), 10)["net"]
    # Phase B — final full-dev model, frozen for Day 6
    fmodel, fscaler = train_lstm(close)
    path = ROOT / "models" / f"{t}_lstm.pt"
    torch.save(fmodel.state_dict(), path)
    (ROOT / "models" / f"{t}_scaler.json").write_text(json.dumps(
        {"lo": fscaler[0], "hi": fscaler[1]}))
    report.setdefault("frozen_models", {})[t] = {
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "trained_on": f"dev<{split_dev_oos(frames[t])[0].Date.max().date()}"}
    print(f"{t}: frozen full-dev weights -> models/{t}_lstm.pt", flush=True)

port = {k: portfolio_net(v) for k, v in nets.items()}
report["traded"] = {
    k: {"sharpe_net10bps": sharpe(v),
        "total_net_return": float((1 + v).prod() - 1)}
    for k, v in port.items()}
report["traded"]["lstm_vs_persistence_paired"] = paired_delta(port["lstm"], port["persistence"])
report["traded"]["lstm_vs_buyhold_paired"] = paired_delta(port["lstm"], port["buy_and_hold"])

(ROOT / "reports").mkdir(exist_ok=True)
(ROOT / "reports" / "day4_lstm_dev.json").write_text(json.dumps(report, indent=2))
print("\nlstm vs persistence:", report["traded"]["lstm_vs_persistence_paired"])
print("lstm vs buy&hold:   ", report["traded"]["lstm_vs_buyhold_paired"])
print("saved -> reports/day4_lstm_dev.json")
