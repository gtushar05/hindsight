"""Day-2 engine tests. The exit criteria:
1. The frozen accounting formula is implemented EXACTLY (hand-computed case).
2. No-lookahead is mechanical: every strategy passes assert_causal, and the
   checker demonstrably CATCHES a deliberate cheater.
3. Cost identities/monotonicity hold; a random walk yields ~no gross edge.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hindsight.engine import (backtest, simple_returns, portfolio_net,
                              walk_forward_splits, assert_causal)
from hindsight import strategies as S

DATES = pd.date_range("2020-01-01", periods=4, freq="B")


def series(vals, dates=None):
    return pd.Series(vals, index=dates if dates is not None else
                     pd.date_range("2020-01-01", periods=len(vals), freq="B"),
                     dtype=float)


# ------------------------------------------------- the frozen formula, by hand
def test_backtest_matches_hand_computation():
    close = series([100, 110, 99, 99])
    p = pd.Series([1, 1, 0, 0], index=close.index)
    bt = backtest(close, p, cost_bps=10)
    # r = [+10%, -10%, 0]; dp = [1,0,-1,0] with p_{-1}=0
    # net_1 = 1*0.10 - 0.001*1 = 0.099
    # net_2 = 1*(-0.10) - 0.001*0 = -0.10
    # net_3 = 0*0 - 0.001*1 = -0.001   (exit cost lands the day after)
    assert np.allclose(bt["net"].values, [0.099, -0.10, -0.001])
    assert np.allclose(bt["equity"].iloc[-1],
                       1.099 * 0.90 * 0.999)


def test_first_day_entry_is_costed_and_terminal_open_position_is_not():
    close = series([100, 100, 100])
    p = pd.Series([1, 1, 1], index=close.index)      # enter day 0, never exit
    bt = backtest(close, p, cost_bps=10)
    assert np.allclose(bt["cost"].values, [0.001, 0.0])   # entry only
    assert bt["net"].sum() == pytest.approx(-0.001)


def test_zero_cost_net_equals_gross():
    rng = np.random.default_rng(0)
    close = series(100 * np.cumprod(1 + rng.normal(0, 0.01, 200)))
    p = S.persistence(close)
    bt = backtest(close, p, cost_bps=0)
    assert np.allclose(bt["net"], bt["gross"])


def test_cost_monotonicity():
    rng = np.random.default_rng(1)
    close = series(100 * np.cumprod(1 + rng.normal(0, 0.01, 300)))
    p = S.mean_reversion_sma5(close)
    totals = [backtest(close, p, cost_bps=c)["net"].sum() for c in (0, 5, 10, 25)]
    assert totals == sorted(totals, reverse=True)


def test_positions_validation():
    close = series([100, 101, 102])
    with pytest.raises(ValueError, match="index"):
        backtest(close, pd.Series([1, 0], index=close.index[:2]))
    with pytest.raises(ValueError, match="0 or 1"):
        backtest(close, pd.Series([2, 0, 1], index=close.index))


# -------------------------------------------------------------- no lookahead
STRATS = [("buy_and_hold", S.buy_and_hold), ("persistence", S.persistence),
          ("momentum63", lambda c: S.momentum(c, 63)),
          ("meanrev", S.mean_reversion_sma5)]


@pytest.mark.parametrize("name,strat", STRATS)
def test_every_strategy_is_causal(name, strat):
    rng = np.random.default_rng(7)
    close = series(100 * np.cumprod(1 + rng.normal(0, 0.01, 400)))
    for at in (50, 150, 398):
        assert assert_causal(strat, close, at), (name, at)


def test_causality_checker_catches_a_cheater():
    def cheater(close: pd.Series) -> pd.Series:   # peeks at the future mean
        return (close < close.mean()).astype(int)
    rng = np.random.default_rng(8)
    close = series(100 * np.cumprod(1 + rng.normal(0, 0.01, 300)))
    assert not assert_causal(cheater, close, 100)


def test_random_walk_gives_no_gross_edge():
    """On a seeded random walk, persistence has ~zero gross mean return —
    the engine doesn't manufacture edge."""
    rng = np.random.default_rng(42)
    close = series(100 * np.cumprod(1 + rng.normal(0, 0.01, 5000)))
    bt = backtest(close, S.persistence(close), cost_bps=0)
    ann_mean = bt["gross"].mean() * 252
    assert abs(ann_mean) < 0.05


# ------------------------------------------------------------ walk-forward
def test_walk_forward_purge_and_coverage():
    idx = pd.RangeIndex(1000)
    splits = list(walk_forward_splits(idx, min_train=250, test_span=100, purge=60))
    assert splits, "must yield at least one split"
    seen = []
    for train, test in splits:
        assert len(train) >= 250
        assert train.max() < test.min()
        assert test.min() - train.max() - 1 == 60        # exact purge gap
        assert len(test) <= 100
        seen.extend(test.tolist())
    assert seen == sorted(set(seen))                      # no overlap, ordered
    assert seen[0] == 310 and seen[-1] == 999             # full tail covered


def test_walk_forward_rejects_bad_params():
    with pytest.raises(ValueError):
        list(walk_forward_splits(pd.RangeIndex(10), 0, 5))


# --------------------------------------------------------------- portfolio
def test_portfolio_is_daily_equal_weight_mean():
    a = pd.Series([0.01, 0.02], index=DATES[:2])
    b = pd.Series([0.03, -0.02], index=DATES[:2])
    port = portfolio_net({"A": a, "B": b})
    assert np.allclose(port.values, [0.02, 0.0])


def test_portfolio_rejects_diverging_calendars():
    a = pd.Series([0.01], index=DATES[:1])
    b = pd.Series([0.01, 0.02], index=DATES[:2])
    with pytest.raises(ValueError, match="calendars"):
        portfolio_net({"A": a, "B": b})
