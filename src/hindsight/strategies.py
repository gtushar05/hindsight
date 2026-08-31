"""The pre-registered strategy rules — PREREGISTRATION.md §5–§6, verbatim.

Each takes the adjusted-close series and returns p_t ∈ {0, 1} on the same
index. All are vectorized but causal (only information ≤ t reaches p_t);
tests enforce that mechanically via engine.assert_causal. Undefined early
rows (before a lookback exists) are flat — being out of the market until
the rule can speak is itself part of each rule.
"""

from __future__ import annotations

import pandas as pd


def buy_and_hold(close: pd.Series) -> pd.Series:
    """p_t = 1 always (first-day entry is costed by the engine)."""
    return pd.Series(1, index=close.index)


def persistence(close: pd.Series) -> pd.Series:
    """p_t = 1 iff r_t > 0 — yesterday up, long today (H1's comparator)."""
    r = close.pct_change()
    return (r > 0).astype(int)


def momentum(close: pd.Series, k: int) -> pd.Series:
    """p_t = 1 iff C_t > C_{t−k}; k frozen on dev per PREREG §6."""
    return (close > close.shift(k)).astype(int)


def mean_reversion_sma5(close: pd.Series) -> pd.Series:
    """p_t = 1 iff C_t < SMA_5(C_t) — contrarian, parameter fixed."""
    sma = close.rolling(5).mean()
    return (close < sma).astype(int)
