"""Day 5: pre-registered baselines on the DEV window only.

Evaluates buy&hold / persistence / momentum(k in {63,126,252}) /
mean-reversion-SMA5 per ticker and as the equal-weight portfolio, at the
pre-committed cost grid {0,5,10,25} bps. Selects momentum's k by highest
net portfolio Sharpe at 10 bps ON DEV (PREREG §6) and freezes it into
data/FROZEN_PARAMS.json — the Day-6 runner reads that file, so the choice
is committed before the sealed window is ever touched. All three k results
are published (no silent cherry-pick).
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hindsight.data import TICKERS, load_all, split_dev_oos
from hindsight.engine import backtest, portfolio_net
from hindsight.metrics import summary, sharpe
from hindsight.bootstrap import paired_delta
from hindsight import strategies as S

COSTS = [0, 5, 10, 25]
RULES = {"buy_and_hold": S.buy_and_hold, "persistence": S.persistence,
         "mom_63": lambda c: S.momentum(c, 63),
         "mom_126": lambda c: S.momentum(c, 126),
         "mom_252": lambda c: S.momentum(c, 252),
         "meanrev_sma5": S.mean_reversion_sma5}

frames, _ = load_all()
dev_close = {}
for t in TICKERS:
    dev, _oos = split_dev_oos(frames[t])
    dev_close[t] = dev.set_index("Date").Close

report = {"window": "dev only", "costs_bps": COSTS, "strategies": {}}
port_net_10 = {}
for name, rule in RULES.items():
    entry = {"per_ticker_10bps": {}, "portfolio": {}}
    for c in COSTS:
        nets = {t: backtest(dev_close[t], rule(dev_close[t]), c)["net"]
                for t in TICKERS}
        port = portfolio_net(nets)
        entry["portfolio"][f"{c}bps"] = {
            "sharpe": sharpe(port),
            "total_net_return": float((1 + port).prod() - 1)}
        if c == 10:
            port_net_10[name] = port
            for t in TICKERS:
                bt = backtest(dev_close[t], rule(dev_close[t]), 10)
                entry["per_ticker_10bps"][t] = summary(bt)
    report["strategies"][name] = entry
    p10 = entry["portfolio"]["10bps"]
    print(f"{name:<14} dev portfolio: sharpe(10bps) {p10['sharpe']:+.3f}  "
          f"total {p10['total_net_return']:+8.1%}", flush=True)

# ---- freeze momentum k (PREREG §6) ----
ks = {k: report["strategies"][f"mom_{k}"]["portfolio"]["10bps"]["sharpe"]
      for k in (63, 126, 252)}
k_star = max(ks, key=ks.get)
(ROOT / "data" / "FROZEN_PARAMS.json").write_text(json.dumps(
    {"momentum_k": k_star, "selected_on": "dev, net portfolio Sharpe @10bps",
     "candidates": ks}, indent=2))
print(f"\nfrozen momentum k* = {k_star}  (candidates: {ks})")

# ---- dev-side paired previews (decisions belong to Day 6 / OOS) ----
report["paired_dev_preview"] = {
    f"mom_{k_star}_vs_buyhold": paired_delta(port_net_10[f"mom_{k_star}"],
                                             port_net_10["buy_and_hold"]),
    "meanrev_vs_buyhold": paired_delta(port_net_10["meanrev_sma5"],
                                       port_net_10["buy_and_hold"]),
    "persistence_vs_buyhold": paired_delta(port_net_10["persistence"],
                                           port_net_10["buy_and_hold"]),
}
for k, v in report["paired_dev_preview"].items():
    print(f"{k}: delta {v['delta_point']:+.3f} CI [{v['lo']:+.3f}, {v['hi']:+.3f}] -> {v['verdict']}")

(ROOT / "reports").mkdir(exist_ok=True)
(ROOT / "reports" / "day5_baselines.json").write_text(json.dumps(report, indent=2))
print("saved -> reports/day5_baselines.json")
