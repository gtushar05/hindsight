"""Metrics — PREREGISTRATION.md §3, frozen formulas only.

Every function takes the engine's output series and computes exactly what
the protocol pinned; nothing configurable that the protocol didn't leave
configurable. Sharpe with zero variance is reported as 0.0 (with the
convention noted in the protocol) rather than raising or returning inf.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

ANN = 252


def sharpe(net: pd.Series) -> float:
    """mean/std(ddof=1) × √252, rf = 0; 0.0 when variance is zero."""
    if len(net) < 2:
        return 0.0
    sd = net.std(ddof=1)
    if sd == 0 or np.isnan(sd):
        return 0.0
    return float(net.mean() / sd * np.sqrt(ANN))


def max_drawdown(net: pd.Series) -> float:
    """min(E_t / cummax(E_t) − 1) on the compounded equity curve (≤ 0)."""
    equity = (1.0 + net).cumprod()
    return float((equity / equity.cummax() - 1.0).min())


def annualized_turnover(turnover: pd.Series) -> float:
    """252 × mean |Δp| — one-way trades per year."""
    return float(ANN * turnover.mean())


def hit_rate(net: pd.Series, exposure: pd.Series) -> float:
    """Fraction of net>0 days among days the strategy was in the market
    (exposure = p_t earning that day). NaN when never exposed."""
    exposed = exposure == 1
    if not exposed.any():
        return float("nan")
    return float((net[exposed] > 0).mean())


def summary(bt: pd.DataFrame) -> dict:
    """All §3 metrics for one engine.backtest() frame."""
    return {
        "sharpe": sharpe(bt["net"]),
        "max_drawdown": max_drawdown(bt["net"]),
        "annualized_turnover": annualized_turnover(bt["turnover"]),
        "hit_rate": hit_rate(bt["net"], bt["exposure"]),
        "total_net_return": float((1.0 + bt["net"]).prod() - 1.0),
        "n_days": int(len(bt)),
    }
