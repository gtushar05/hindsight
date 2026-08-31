"""THE ONE-SHOT OOS RUNNER — written and committed on Day 5, executed
exactly once on Day 6 (PREREGISTRATION §1 analysis-code freeze).

It adds no strategy logic: every rule, metric, and the bootstrap come from
modules committed by Day 3; the LSTM loads the Day-4-frozen weights (sha256
verified against reports/day4_lstm_dev.json before use); momentum's k comes
from the Day-5-frozen data/FROZEN_PARAMS.json. Output: reports/day6_oos.json
+ two dependency-free SVGs. Results are published whichever way they land.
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
from hindsight.metrics import summary, sharpe
from hindsight.bootstrap import paired_delta
from hindsight.lstm import (WINDOW, PriceLSTM, predict_next_close,
                            positions_from_predictions, exhibit_metrics)
from hindsight import strategies as S

COSTS = [0, 5, 10, 25]
K = json.loads((ROOT / "data" / "FROZEN_PARAMS.json").read_text())["momentum_k"]
DAY4 = json.loads((ROOT / "reports" / "day4_lstm_dev.json").read_text())

frames, _ = load_all()
oos_close, full_close, models, scalers = {}, {}, {}, {}
for t in TICKERS:
    dev, oos = split_dev_oos(frames[t])
    full_close[t] = frames[t].set_index("Date").Close
    oos_close[t] = oos.set_index("Date").Close
    path = ROOT / "models" / f"{t}_lstm.pt"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == \
        DAY4["frozen_models"][t]["sha256"], f"{t}: frozen weights drifted"
    m = PriceLSTM(); m.load_state_dict(torch.load(path)); m.eval()
    models[t] = m
    sc = json.loads((ROOT / "models" / f"{t}_scaler.json").read_text())
    scalers[t] = (sc["lo"], sc["hi"])

report = {"protocol": "PREREGISTRATION.md — one-shot OOS evaluation",
          "momentum_k": K, "costs_bps": COSTS,
          "exhibit": {}, "strategies": {}, "verdicts": {}}

# LSTM predictions over the full series (windows may span the boundary —
# the DECISIONS graded all lie in OOS; weights/scalers are dev-frozen),
# then restricted to OOS decision days.
positions_lstm = {}
for t in TICKERS:
    pred = predict_next_close(models[t], scalers[t], full_close[t])
    pred_oos = pred[pred.index >= oos_close[t].index[0]]
    report["exhibit"][t] = exhibit_metrics(pred_oos, full_close[t])
    positions_lstm[t] = positions_from_predictions(
        pred_oos, oos_close[t])

RULES = {"lstm": None, "persistence": S.persistence,
         f"mom_{K}": lambda c: S.momentum(c, K),
         "meanrev_sma5": S.mean_reversion_sma5,
         "buy_and_hold": S.buy_and_hold}

port10 = {}
for name, rule in RULES.items():
    entry = {"per_ticker_10bps": {}, "portfolio": {}}
    for c in COSTS:
        nets = {}
        for t in TICKERS:
            p = positions_lstm[t] if name == "lstm" else rule(oos_close[t])
            nets[t] = backtest(oos_close[t], p, c)["net"]
        port = portfolio_net(nets)
        entry["portfolio"][f"{c}bps"] = {
            "sharpe": sharpe(port),
            "total_net_return": float((1 + port).prod() - 1)}
        if c == 10:
            port10[name] = port
            for t in TICKERS:
                p = positions_lstm[t] if name == "lstm" else rule(oos_close[t])
                entry["per_ticker_10bps"][t] = summary(
                    backtest(oos_close[t], p, 10))
    report["strategies"][name] = entry

report["verdicts"] = {
    "H1_lstm_vs_persistence": paired_delta(port10["lstm"], port10["persistence"]),
    "H1_lstm_vs_buyhold": paired_delta(port10["lstm"], port10["buy_and_hold"]),
    f"H2_mom{K}_vs_buyhold": paired_delta(port10[f"mom_{K}"], port10["buy_and_hold"]),
    "H2_meanrev_vs_buyhold": paired_delta(port10["meanrev_sma5"], port10["buy_and_hold"]),
}

(ROOT / "reports" / "day6_oos.json").write_text(json.dumps(report, indent=2))


# ---- dependency-free SVG charts ----
def svg_equity(port10: dict, path: Path):
    W, H, pad = 640, 360, 46
    colors = {"buy_and_hold": "#1f4e8c", "lstm": "#a33c3c", "persistence": "#9a5410",
              f"mom_{K}": "#1e6f4a", "meanrev_sma5": "#6b5b95"}
    curves = {k: (1 + v).cumprod() for k, v in port10.items()}
    lo = min(c.min() for c in curves.values()); hi = max(c.max() for c in curves.values())
    n = len(next(iter(curves.values())))
    def x(i): return pad + i / (n - 1) * (W - 2 * pad)
    def y(v): return H - pad - (v - lo) / (hi - lo) * (H - 2 * pad)
    lines, labels = [], []
    for j, (k, c) in enumerate(curves.items()):
        pts = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(c.values))
        col = colors.get(k, "#555")
        lines.append(f'<polyline fill="none" stroke="{col}" stroke-width="1.8" points="{pts}"/>')
        labels.append(f'<text x="{W-pad+4}" y="{y(c.values[-1]):.0f}" font-size="11" fill="{col}">{k}</text>')
    path.write_text(f'''<svg xmlns="http://www.w3.org/2000/svg" width="{W+90}" height="{H}" font-family="sans-serif">
<rect width="{W+90}" height="{H}" fill="white"/>
<text x="{W/2}" y="22" text-anchor="middle" font-size="14" font-weight="bold">OOS equity curves (net, 10 bps) — one-shot evaluation</text>
<line x1="{pad}" y1="{H-pad}" x2="{W-pad}" y2="{H-pad}" stroke="#333"/>
{''.join(lines)}{''.join(labels)}</svg>''')


def svg_verdicts(verdicts: dict, path: Path):
    W, rowh, pad = 640, 44, 46
    H = pad * 2 + rowh * len(verdicts)
    lo = min(v["lo"] for v in verdicts.values()); hi = max(v["hi"] for v in verdicts.values())
    span = max(hi, 0) - min(lo, 0) or 1
    def x(v): return pad + (v - min(lo, 0)) / span * (W - 2 * pad)
    rows = []
    for i, (k, v) in enumerate(verdicts.items()):
        cy = pad + rowh * (i + 0.5)
        col = "#1e6f4a" if v["verdict"] != "not separable" else "#888"
        rows.append(
            f'<line x1="{x(v["lo"]):.0f}" y1="{cy}" x2="{x(v["hi"]):.0f}" y2="{cy}" stroke="{col}" stroke-width="3"/>'
            f'<circle cx="{x(v["delta_point"]):.0f}" cy="{cy}" r="4" fill="{col}"/>'
            f'<text x="{pad}" y="{cy-10}" font-size="11">{k}: [{v["lo"]:+.2f}, {v["hi"]:+.2f}] — {v["verdict"]}</text>')
    zx = x(0)
    path.write_text(f'''<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" font-family="sans-serif">
<rect width="{W}" height="{H}" fill="white"/>
<text x="{W/2}" y="24" text-anchor="middle" font-size="14" font-weight="bold">Paired Sharpe-delta 95% CIs (net, 10 bps)</text>
<line x1="{zx:.0f}" y1="{pad-6}" x2="{zx:.0f}" y2="{H-pad+6}" stroke="#333" stroke-dasharray="4 3"/>
{''.join(rows)}</svg>''')


svg_equity(port10, ROOT / "reports" / "day6_equity.svg")
svg_verdicts(report["verdicts"], ROOT / "reports" / "day6_verdicts.svg")

print(json.dumps({k: v["verdict"] for k, v in report["verdicts"].items()}, indent=1))
for name in RULES:
    p = report["strategies"][name]["portfolio"]["10bps"]
    print(f"{name:<14} OOS sharpe(10bps) {p['sharpe']:+.3f}  total {p['total_net_return']:+8.1%}")
print("saved -> reports/day6_oos.json + day6_equity.svg + day6_verdicts.svg")
