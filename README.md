# Hindsight — a walk-forward backtesting engine that refuses to cheat

[![CI](https://github.com/gtushar05/hindsight/actions/workflows/ci.yml/badge.svg)](https://github.com/gtushar05/hindsight/actions/workflows/ci.yml)
![tests](https://img.shields.io/badge/tests-48_passing-brightgreen)
![protocol](https://img.shields.io/badge/evaluation-one--shot_·_pre--registered-blue)
![license](https://img.shields.io/badge/license-MIT-lightgrey)

**Purged walk-forward splits · frozen cost accounting · circular block-bootstrap
Sharpe CIs · and a pre-registered, hash-sealed out-of-sample window evaluated
exactly once.** The subject of the exhibit is the most-built student project in
finance: an LSTM trained on closing prices.

## The exhibit, in three numbers

On the sealed 2023–25 window (evaluated once, tag
[`oos-one-shot`](https://github.com/gtushar05/hindsight/releases/tag/oos-one-shot),
results published as-is):

1. **The model predicts yesterday.** On all four tickers the LSTM's
   "next-day" prediction is closer to *today's* price than to the price it
   claims to predict (e.g. JPM: MAE 7.67 to today vs 8.22 to target);
   predicted-vs-realized *return* correlation ≤ 0.03.
2. **Its famous accuracy is a leak.** Same model, same training windows —
   fitting the min-max scaler on the full series (the classic notebook move)
   flatters RMSE by **1.3×–4.6×**. Honestly scaled, the LSTM's RMSE is 2–4×
   *worse* than `pred = today's close`. Even the leaky version never beats
   that one-liner.
3. **Traded, it's a coin flip.** At 10 bps costs, LSTM vs the persistence
   rule ("yesterday up → long today"): paired Sharpe delta **−0.28,
   95% CI [−1.25, +0.73] — not separable.** Exactly as pre-registered.

## The one-shot scoreboard (OOS, net of 10 bps, equal-weight portfolio)

| Strategy | Sharpe | Total return | vs buy & hold (paired 95% CI) |
|---|---|---|---|
| Buy & hold | **+1.47** | **+81.0%** | — |
| Momentum-126 | +0.79 | +22.2% | beaten: [−1.43, −0.04] |
| Persistence | +0.53 | +13.7% | — |
| LSTM | +0.25 | +4.0% | beaten: [−2.15, −0.37] |
| Mean-reversion (SMA5) | +0.12 | +2.1% | beaten: [−2.31, −0.57] |

The pre-registration predicted momentum and mean-reversion would not *both*
beat buy-and-hold. The sealed window said something stronger: **neither did.**
Every timing rule paid transaction costs to sit out chunks of a strong run.
That's a negative result from an instrument built to be trusted either way —
which is the deliverable.

## The protocol (why these numbers are believable)

```
Day 1  data vendored + hashed · OOS window sealed by SHA-256 · protocol frozen
Day 2  engine: net = p_t·r_{t+1} − c·|Δp|, purged walk-forward, causality checks
Day 3  metrics + circular block bootstrap, PAIRED Sharpe-delta CIs
Day 4  LSTM (spec pinned in the protocol) trained on dev · weights frozen + hashed
Day 5  baselines on dev · momentum k frozen · leak quantified · Day-6 runner committed
Day 6  the runner executes ONCE on the sealed window · results published as-is
```

- **Pre-registration before code:** [PREREGISTRATION.md](PREREGISTRATION.md)
  pins the accounting formula, metric formulas (down to the ddof), the
  bootstrap, the decision rule, the LSTM's architecture (so no strawman is
  possible), the strategy grids, and both hypotheses — committed before any
  model existed, hardened by an adversarial review pass over the draft.
- **No-lookahead is mechanical, not promised:** `assert_causal()` perturbs
  every price after day *t* and requires positions ≤ *t* to be bit-identical;
  the test suite proves the checker catches a deliberate future-peeking
  cheater. Same treatment for the frozen LSTM's predictions.
- **Everything that could drift is hashed:** the data files, the OOS slices,
  the model weights (verified before the one-shot loads them), the momentum
  parameter — with a grep tripwire failing CI if any module touches the
  sealed window early, and a freeze that can't silently re-stamp itself.
- **Paired inference:** strategies are compared on identical bootstrap
  resamples, cancelling common market noise — the paired CI is >10× tighter
  than solo CIs (demonstrated in tests), which is what makes "not separable"
  a statement rather than an excuse.

## Would you trade this?

**No — and that's the point.** Four mega-caps chosen in 2026 (selection bias
stated in the protocol, direction favoring the passive benchmark), long/flat
only, linear costs, one period. The deliverable is not an edge; it's the
harness and the discipline that produce verdicts you can trust — including
the verdict that there is no edge here.

## Run it

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e . && pip install pytest torch   # torch only for the LSTM exhibit

pytest -q                        # 48 tests (LSTM tests skip without torch)
python scripts/day5_baselines.py # dev-window baselines (OOS stays sealed)
```

`scripts/day6_oos.py` has already consumed the one-shot window; re-running it
reproduces the published numbers from the frozen artifacts but grants no new
evaluation — the protocol spends the window once.

## Repo map

| Path | What |
|---|---|
| `src/hindsight/engine.py` | the frozen accounting formula, purged walk-forward, `assert_causal` |
| `src/hindsight/metrics.py` · `bootstrap.py` | pinned metric formulas; circular block bootstrap + paired deltas |
| `src/hindsight/lstm.py` · `strategies.py` | the pinned exhibit model; the four pre-registered rules |
| `data/` | vendored CSVs + MANIFEST + frozen hashes + frozen momentum k |
| `models/` | Day-4-frozen LSTM weights (sha-verified by the one-shot runner) |
| `reports/` | every number above as JSON + the equity/verdict SVGs |
| `PREREGISTRATION.md` | the frozen protocol |

Sibling projects, same doctrine (verified components, pre-registered
evaluation, honest negatives):
[Incremental](https://github.com/gtushar05/incremental) ·
[Entitled](https://github.com/gtushar05/entitled)
