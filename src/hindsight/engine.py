"""The backtesting engine — PREREGISTRATION.md §2, executable.

Everything here implements the FROZEN conventions and nothing else:
  net_{t+1} = p_t · r_{t+1} − c · |p_t − p_{t−1}|,   p_{−1} = 0
positions long-or-flat, first entry costed, no terminal liquidation,
simple returns on adjusted Close, cost in bps of one-way turnover.

Design note on causality: strategies are vectorized functions over the
full price series (fast, simple). Causality is therefore not an API
promise — it is ENFORCED MECHANICALLY by assert_causal(), which perturbs
the future and requires history to be bit-identical, and by the test
suite that runs it against every strategy (and proves it catches a
deliberate cheater).
"""

from __future__ import annotations

from typing import Callable, Iterator

import numpy as np
import pandas as pd

BPS = 1e-4


def simple_returns(close: pd.Series) -> pd.Series:
    """r_t = C_t / C_{t−1} − 1 (simple returns on adjusted Close)."""
    return close.pct_change()


def backtest(close: pd.Series, positions: pd.Series,
             cost_bps: float = 10.0) -> pd.DataFrame:
    """Apply the frozen accounting formula.

    `positions` is p_t ∈ {0, 1}, indexed exactly like `close`; p_t is the
    position decided at t's close, earning day t+1's return. Returns a
    frame indexed from the SECOND date (the first has no return), with
    gross, cost, net, and equity columns; `turnover` is |Δp| dated on the
    decision day t and shifted onto t+1 where its cost lands.
    """
    if not close.index.equals(positions.index):
        raise ValueError("positions index must equal close index")
    if not positions.isin([0, 1]).all():
        raise ValueError("positions must be 0 or 1 (long-or-flat only)")
    r = simple_returns(close)
    p = positions.astype(float)
    dp = p.diff()
    dp.iloc[0] = p.iloc[0]                    # p_{−1} = 0: first entry costed
    gross = p.shift(1) * r                    # p_t earns r_{t+1}
    cost = cost_bps * BPS * dp.abs().shift(1) # |p_t − p_{t−1}| booked at t+1
    out = pd.DataFrame({"gross": gross, "cost": cost,
                        "net": gross - cost,
                        "turnover": dp.abs().shift(1),   # |Δp| landing that day
                        "exposure": p.shift(1)}).iloc[1:] # the p_t earning it
    out["equity"] = (1.0 + out["net"]).cumprod()
    return out


def portfolio_net(nets: dict[str, pd.Series]) -> pd.Series:
    """PREREG §3: daily-rebalanced equal weight = simple mean of the
    per-ticker net-return series (identical calendars enforced)."""
    df = pd.DataFrame(nets)
    if df.isna().any().any():
        raise ValueError("calendars diverge — align explicitly before pooling")
    return df.mean(axis=1)


def walk_forward_splits(index: pd.Index, min_train: int, test_span: int,
                        purge: int = 0) -> Iterator[tuple[pd.Index, pd.Index]]:
    """Anchored expanding walk-forward with a purge gap.

    Yields (train_idx, test_idx): train = index[: s − purge],
    test = index[s : s + test_span], stepping s by test_span. The purge
    gap keeps any lookback window that ENDS in training from overlapping
    rows the test set will predict (e.g. purge=60 for a 60-day LSTM
    input window).
    """
    if min_train <= 0 or test_span <= 0 or purge < 0:
        raise ValueError("min_train/test_span must be positive, purge >= 0")
    n = len(index)
    s = min_train + purge
    while s < n:
        yield index[: s - purge], index[s: s + test_span]
        s += test_span


def assert_causal(strategy: Callable[[pd.Series], pd.Series],
                  close: pd.Series, at: int, bump: float = 1.5) -> bool:
    """Mechanical no-lookahead check: multiply every close AFTER position
    `at` by `bump`; positions up to and including `at` must be
    bit-identical. Returns True iff the strategy is causal at that cut."""
    base = strategy(close).iloc[: at + 1]
    perturbed = close.copy()
    perturbed.iloc[at + 1:] = perturbed.iloc[at + 1:] * bump
    after = strategy(perturbed).iloc[: at + 1]
    return base.equals(after)
