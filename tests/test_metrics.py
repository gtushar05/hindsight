"""Day-3 tests: metric formulas verified by hand; bootstrap determinism,
block structure, pairing semantics, and verdict directions."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hindsight.engine import backtest
from hindsight.metrics import (sharpe, max_drawdown, annualized_turnover,
                               hit_rate, summary)
from hindsight.bootstrap import block_index_matrix, bootstrap_ci, paired_delta


def series(vals):
    return pd.Series(vals, index=pd.date_range("2020-01-01",
                     periods=len(vals), freq="B"), dtype=float)


# ------------------------------------------------------------- metrics, by hand
def test_sharpe_hand_case():
    net = series([0.01, 0.02, 0.03])          # mean .02, std(ddof=1) .01
    assert sharpe(net) == pytest.approx(2.0 * np.sqrt(252))


def test_sharpe_degenerate_cases():
    assert sharpe(series([0.01])) == 0.0                    # too short
    assert sharpe(series([0.01, 0.01, 0.01])) == 0.0        # zero variance


def test_max_drawdown_hand_case():
    net = series([0.10, -0.50, 0.10])   # equity 1.1 -> .55 -> .605
    assert max_drawdown(net) == pytest.approx(-0.5)
    assert max_drawdown(series([0.01, 0.02])) == pytest.approx(0.0)


def test_turnover_and_hit_rate_from_engine_frame():
    close = series([100, 110, 99, 99])
    p = pd.Series([1, 1, 0, 0], index=close.index)
    bt = backtest(close, p, cost_bps=10)
    # turnover column: [1, 0, 1] (entry day1, exit lands day3)
    assert list(bt["turnover"]) == [1.0, 0.0, 1.0]
    assert annualized_turnover(bt["turnover"]) == pytest.approx(252 * 2 / 3)
    # exposure [1, 1, 0]; exposed nets [0.099, -0.10] -> hit rate 1/2;
    # the unexposed exit-cost day (net -0.001) must NOT count
    assert hit_rate(bt["net"], bt["exposure"]) == pytest.approx(0.5)


def test_hit_rate_nan_when_never_exposed():
    close = series([100, 101, 102])
    p = pd.Series([0, 0, 0], index=close.index)
    bt = backtest(close, p)
    assert np.isnan(hit_rate(bt["net"], bt["exposure"]))


def test_summary_keys():
    close = series(list(100 + np.arange(30.0)))
    bt = backtest(close, pd.Series(1, index=close.index))
    s = summary(bt)
    assert set(s) == {"sharpe", "max_drawdown", "annualized_turnover",
                      "hit_rate", "total_net_return", "n_days"}
    assert s["n_days"] == 29


# ----------------------------------------------------------------- bootstrap
def test_block_indices_shape_range_and_contiguity():
    m = block_index_matrix(100, n_boot=50, block=21, seed=1)
    assert m.shape == (50, 100)
    assert m.min() >= 0 and m.max() < 100
    row = m[0]
    # inside a block, indices advance by 1 mod n
    for j in range(20):                       # first block of row 0
        assert row[j + 1] == (row[j] + 1) % 100


def test_bootstrap_deterministic_under_seed():
    rng = np.random.default_rng(3)
    net = series(rng.normal(0.0005, 0.01, 400))
    a = bootstrap_ci(net, seed=42)
    b = bootstrap_ci(net, seed=42)
    c = bootstrap_ci(net, seed=7)
    assert a == b and a != c


def test_bootstrap_ci_brackets_point_and_zero_mean_contains_zero():
    rng = np.random.default_rng(4)
    net = series(rng.normal(0.0, 0.01, 800))       # true Sharpe 0
    ci = bootstrap_ci(net)
    assert ci["lo"] <= ci["point"] <= ci["hi"]
    assert ci["lo"] < 0 < ci["hi"]


# ------------------------------------------------------------------- pairing
def test_paired_identical_series_is_not_separable():
    rng = np.random.default_rng(5)
    net = series(rng.normal(0.0005, 0.01, 500))
    d = paired_delta(net, net.copy())
    assert d["delta_point"] == 0.0 and d["lo"] == 0.0 and d["hi"] == 0.0
    assert d["verdict"] == "not separable"


def test_paired_constant_shift_separates_with_direction():
    rng = np.random.default_rng(6)
    b = series(rng.normal(0.0, 0.01, 600))
    a = b + 0.0008                       # same noise, strictly higher mean
    d = paired_delta(a, b)
    assert d["verdict"] == "A beats B" and d["lo"] > 0
    rev = paired_delta(b, a)
    assert rev["verdict"] == "B beats A" and rev["hi"] < 0


def test_paired_requires_alignment():
    a = series([0.01] * 5)
    with pytest.raises(ValueError, match="length"):
        paired_delta(a, series([0.01] * 4))
    b = a.copy()
    b.index = b.index + pd.Timedelta(days=1)
    with pytest.raises(ValueError, match="index"):
        paired_delta(a, b)


def test_pairing_cancels_common_noise():
    """The reason pairing exists: for A = B + tiny edge, the PAIRED delta
    CI must be far tighter than the width implied by each series' own CI."""
    rng = np.random.default_rng(9)
    b = series(rng.normal(0.0004, 0.012, 700))
    a = b + 0.0003
    solo_a, solo_b = bootstrap_ci(a), bootstrap_ci(b)
    d = paired_delta(a, b)
    solo_width = (solo_a["hi"] - solo_a["lo"]) + (solo_b["hi"] - solo_b["lo"])
    paired_width = d["hi"] - d["lo"]
    assert paired_width < solo_width / 10
