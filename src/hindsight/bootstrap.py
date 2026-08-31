"""Uncertainty — PREREGISTRATION.md §4, frozen procedure.

Circular moving-block bootstrap for dependent daily returns: ordinary
(i.i.d.) resampling would understate uncertainty because returns cluster;
resampling whole 21-day blocks preserves the short-range dependence.

Pairing is the load-bearing idea for comparisons: strategy A and B are
resampled on IDENTICAL block indices, so common market noise cancels
inside each resample and the delta distribution reflects the strategies'
difference, not the market's mood. Same discipline as Incremental's
paired holdout deltas.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from .metrics import sharpe

N_BOOT = 2000
BLOCK = 21
SEED = 42


def block_index_matrix(n: int, n_boot: int = N_BOOT, block: int = BLOCK,
                       seed: int = SEED) -> np.ndarray:
    """(n_boot, n) integer matrix of circular moving-block indices.

    Each row: draw block starts uniformly, take `block` consecutive
    positions wrapping at n, concatenate, truncate to n. Generated once so
    paired comparisons can share rows exactly."""
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=(n_boot, n_blocks))       # (B, k)
    offsets = np.arange(block)                                  # (block,)
    idx = (starts[:, :, None] + offsets[None, None, :]) % n     # (B, k, block)
    return idx.reshape(n_boot, -1)[:, :n]


def bootstrap_ci(net: pd.Series, stat: Callable = sharpe,
                 n_boot: int = N_BOOT, block: int = BLOCK,
                 seed: int = SEED) -> dict:
    """Percentile CI (2.5%, 97.5%) of `stat` under the block bootstrap."""
    vals = net.to_numpy()
    idx = block_index_matrix(len(vals), n_boot, block, seed)
    stats = np.array([stat(pd.Series(vals[row])) for row in idx])
    return {"point": float(stat(net)),
            "lo": float(np.percentile(stats, 2.5)),
            "hi": float(np.percentile(stats, 97.5))}


def paired_delta(net_a: pd.Series, net_b: pd.Series, stat: Callable = sharpe,
                 n_boot: int = N_BOOT, block: int = BLOCK,
                 seed: int = SEED) -> dict:
    """CI on stat(A) − stat(B) with IDENTICAL resample rows, plus the
    frozen §4 verdict: 'A beats B' / 'B beats A' iff the 95% CI excludes
    0, else 'not separable'."""
    if len(net_a) != len(net_b):
        raise ValueError("paired series must have equal length")
    if not net_a.index.equals(net_b.index):
        raise ValueError("paired series must share the same index")
    a, b = net_a.to_numpy(), net_b.to_numpy()
    idx = block_index_matrix(len(a), n_boot, block, seed)
    deltas = np.array([stat(pd.Series(a[row])) - stat(pd.Series(b[row]))
                       for row in idx])
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    if lo > 0:
        verdict = "A beats B"
    elif hi < 0:
        verdict = "B beats A"
    else:
        verdict = "not separable"
    return {"delta_point": float(stat(net_a) - stat(net_b)),
            "lo": float(lo), "hi": float(hi), "verdict": verdict}
