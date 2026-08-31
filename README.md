# Hindsight — a walk-forward backtesting engine that refuses to cheat

**Purged walk-forward splits · transaction-cost accounting · block-bootstrap
Sharpe CIs · and a pre-registered, hash-frozen out-of-sample window.**

> 🚧 Day 1 of a 7-day build. The centerpiece exhibit (Days 4–6): the clichéd
> LSTM-on-closing-prices student project produces a beautiful RMSE — because
> it learns to predict *yesterday's price* — and after transaction costs its
> traded performance is statistically indistinguishable from a persistence
> rule. Measured, not asserted, on a one-shot sealed window.

## Day 1 state

- **Data:** AAPL, JNJ, JPM, XOM daily OHLCV 2010→2025 (4,024 rows each,
  split- **and dividend-**adjusted closes), vendored from the HF dataset
  `paperswithbacktest/Stocks-Daily-Price` at a pinned revision, with SHA-256
  provenance and documented caveats in [data/MANIFEST.json](data/MANIFEST.json).
- **[PREREGISTRATION.md](PREREGISTRATION.md) frozen before any model
  exists** — and hardened by an adversarial review pass over the draft:
  a 752-trading-day OOS window (2023→2025) sealed by raw-text SHA-256;
  the exact position/cost accounting formula; frozen metric formulas
  (Sharpe ddof, drawdown, turnover, hit rate); the circular-block bootstrap
  and paired decision rule; a fully-specified LSTM (no strawman possible);
  pinned strategy grids; a closed OOS evaluation set; both hypotheses
  pre-committed to publish either way.
- 10 tests enforce the hashes, the loader's fatal-vs-recorded policy, the
  frozen boundary, a split-artifact sanity gate, a self-referential-freeze
  guard, and a grep tripwire that no module touches the sealed window
  before Day 6. CI on every push.

Sibling projects, same doctrine (verified core, pre-registered evaluation,
honest negatives): [Incremental](https://github.com/gtushar05/incremental) ·
[Entitled](https://github.com/gtushar05/entitled)
