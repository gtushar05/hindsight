# Pre-registration — frozen on Day 1, before any model or strategy exists

This document binds the evaluation procedure for everything built later in
this repo. It is committed before a single strategy, model, or metric run
exists; an adversarial review pass over a draft of this document was used to
remove ambiguities *before* freezing. Changing it after Day 1 is a protocol
violation and would be visible in git history.

## 1. Data and split

- Universe: **AAPL, JNJ, JPM, XOM** — daily OHLCV, 2010-01-04 → 2025-12-31,
  4,024 rows/ticker, calendars verified identical. Source: HF dataset
  `paperswithbacktest/Stocks-Daily-Price` at pinned revision `80e9105e…`,
  vendored with SHA-256 provenance in [data/MANIFEST.json](data/MANIFEST.json).
- Prices: `Close` is **split- and dividend-adjusted** (`adj_close`); O/H/L
  back-adjusted by the per-row factor; Volume unadjusted. All returns in this
  project are **simple returns on adjusted Close**: `r_{t+1} = C_{t+1}/C_t − 1`.
- **Development window:** dates `< 2023-01-01` (3,272 rows/ticker).
- **Out-of-sample (OOS) window:** dates `>= 2023-01-01` — 752 trading days
  per ticker (2023-01-03 → 2025-12-31), raw-text slices frozen by SHA-256 in
  [data/PREREG_HASHES.json](data/PREREG_HASHES.json), enforced by tests.
- **One-shot rule:** every design decision (features, windows, model and
  strategy parameters) is made on the development window only. The OOS
  window is evaluated **exactly once**, on Day 6, and all results are
  published regardless of direction.
- **Analysis-code freeze:** the Day-6 OOS runner may execute only strategy
  and metric functions already committed by the end of Day 5; the Day-6
  commit adds no strategy logic.

### Honesty clause

The data is public and historical; pre-registration cannot erase common
knowledge of the era's broad outcomes. What this document binds is the
**procedure**: no statistic, plot, model, or strategy output is computed on
the OOS slice before Day 6 (its hash is the only thing read from it), no OOS
result revises any choice, and the evaluation runs once. Integrity checks
(schema/calendar/hash scans) read full files but compute no returns. The
4-name universe was chosen in 2026 → **selection/survivorship bias is
inherent** and stated up front; its direction *strengthens* the passive
benchmark the timing rules must beat.

## 2. Positions, execution, and costs (every strategy, no exceptions)

- Positions are **per-ticker, long-or-flat**: `p_t ∈ {0, 1}`, unit notional.
  No shorts, no leverage, no fractional sizing.
- `p_t` is decided from information **up to and including day t's close**,
  and earns day *t+1*'s close-to-close return.
- **Net return accounting (the frozen formula):**
  `net_{t+1} = p_t · r_{t+1} − c · |p_t − p_{t−1}|`, with `p_{−1} = 0`
  (the first entry from cash **is** costed) and no forced terminal
  liquidation (an open final position incurs no exit cost; stated, applies
  equally to all strategies).
- **Cost:** `c` = 10 bps (0.0010) per unit of one-way turnover — the base
  case for every decision. Pre-committed sensitivity reporting at
  `c ∈ {0, 5, 25}` bps for every strategy (report-only; no decisions).

## 3. Metrics (frozen formulas)

- **Sharpe (primary):** `mean(net) / std(net, ddof=1) × √252`, risk-free
  rate 0. If `std == 0`, report Sharpe as 0 with a note.
- **Equity curve:** `E_T = Π (1 + net_t)`. **Max drawdown:**
  `min_t (E_t / max_{s≤t} E_s − 1)`.
- **Annualized turnover:** `252 × mean |p_t − p_{t−1}|`.
- **Hit rate:** fraction of days with `net_{t+1} > 0` among days with
  `p_t = 1`.
- **Portfolio (the primary decision series):** daily-rebalanced equal
  weight — the simple mean of the four tickers' net-return series each day
  (calendars are identical; if a future snapshot diverges, the intersection
  calendar applies). Per-ticker results are also reported.

## 4. Uncertainty and the decision rule

- **Circular moving-block bootstrap** on the portfolio daily net-return
  series: block length 21 trading days; blocks drawn with replacement from
  the circularly-wrapped series, concatenated to length ≥ N and truncated
  to N; 2,000 resamples; NumPy `default_rng(42)`; percentile intervals
  (2.5%, 97.5%).
- **Paired comparisons:** identical resample indices across strategies
  (same seed, same blocks); the delta distribution is
  `Sharpe_A − Sharpe_B` per resample.
- **Decision rule (frozen):** “A beats B” iff the paired 95% CI of
  `Sharpe_A − Sharpe_B` excludes 0 at c = 10 bps, with the sign giving the
  direction. Anything else is reported as **“not separable.”**

## 5. H1 — the trap exhibit (pinned so no strawman is possible)

**Model (fully specified):** single-layer LSTM, hidden size 64, followed by
a linear head to one output; input = the previous 60 adjusted closes,
min-max scaled with the scaler fit **on the development window only**;
target = next-day close (same scaling); MSE loss; Adam, lr 1e-3, batch 32,
20 epochs; seeds fixed (`torch.manual_seed(42)`, NumPy 42); trained
**per ticker on dev only**; OOS inference with frozen weights (no
retraining, no recalibration).

**Exhibit metrics (a) and (b) — the mechanics of the illusion:**
- (a) OOS RMSE of the LSTM vs the naive predictor `pred_{t+1} = C_t`.
- (b) Lag-alignment: `MAE(pred_{t+1}, C_t)` vs `MAE(pred_{t+1}, C_{t+1})`
  — the claim is the prediction is closer to *yesterday's* price than to
  the price it purports to predict — and the correlation of predicted
  returns (`pred_{t+1}/C_t − 1`) with realized returns, claimed ≈ 0.
  (Return space, not price levels, where correlation is unfalsifiably high.)

**Trading rule (c):** `p_t = 1 if pred_{t+1} > C_t else 0`.
**Comparators:** buy-and-hold (§6) and the **persistence rule**
`p_t = 1 if r_t > 0 else 0` (yesterday up → long today).
**Pre-committed prediction:** LSTM-rule vs persistence-rule is **not
separable** at 10 bps. Published whichever way it goes. We acknowledge
“not separable” is the null and N=752 limits power — the exhibit's force
is (a)+(b) plus the cost sensitivity, not the null result alone.

## 6. H2 — timing rules vs the passive benchmark (pinned)

- **Time-series momentum:** `p_t = 1 if C_t > C_{t−k} else 0`, with
  `k ∈ {63, 126, 252}` selected once by highest net portfolio Sharpe on the
  development window at 10 bps, frozen in the Day-5 commit.
- **Mean reversion (fixed, no tuning):** `p_t = 1 if C_t < SMA_5(C_t) else 0`.
- **Passive benchmark:** buy-and-hold, `p_t = 1` always (first-day entry
  costed), per ticker and equal-weight portfolio. (SPY was dropped — the
  publisher's ETF dataset is gated; holding the *same* assets is the cleaner
  benchmark for timing rules anyway.)
- **Pre-committed prediction:** momentum and mean-reversion will **not
  both** beat buy-and-hold under §4's rule. Published either way.

## 7. Multiple-comparison exposure (closed set)

Exactly these series are evaluated OOS: LSTM-rule, persistence, momentum
(one frozen k), mean-reversion, buy-and-hold — per ticker and equal-weight
portfolio, at the three cost levels. No other strategy, parameter, or
variant exists to cherry-pick from.

## 8. Known limitations (stated before results)

Selection/survivorship in the 2026-chosen universe; upstream aggregator
trusted at a pinned revision (sanity-gated: no |daily return| > 30%, no
OHLC violations, no missing cells); linear costs with no market impact or
borrow modeling; long/flat only; volume unadjusted; nothing here is
investment advice — the deliverable is the harness and the discipline.
