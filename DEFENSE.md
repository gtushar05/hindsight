# Hindsight — defense pack

Every number cited here is in `reports/` and pinned by the protocol.

## CV bullets (verified against the published numbers)

- **Built Hindsight, a walk-forward backtesting engine (purged splits,
  frozen cost accounting, circular block-bootstrap Sharpe CIs) with a
  pre-registered protocol: data, model weights, and parameters SHA-frozen
  before a one-shot sealed-window evaluation.**
- **Showed a standard LSTM price predictor is statistically
  indistinguishable from a persistence rule after costs (paired CI
  [−1.25, +0.73]) and that its 'accurate' RMSE requires a normalization
  leak (×1.3–4.6 inflation quantified).**

Shorter single-liner if space demands:
- **Built a pre-registered walk-forward backtesting engine; showed an LSTM
  price predictor is indistinguishable from persistence after costs and its
  low RMSE requires a normalization leak (×1.3–4.6).**

## 60-second demo script

1. *(10s)* "Everyone's first finance project is an LSTM on closing prices
   with a beautiful RMSE. I built the instrument that shows why that's an
   illusion — with the evaluation frozen before any model existed."
2. *(20s)* Show the three numbers: predictions closer to *yesterday* than
   to the target on all four tickers; the ×1.3–4.6 RMSE inflation from
   fitting the scaler on the full series; traded at 10 bps, not separable
   from "if yesterday was up, buy" — paired CI straddling zero.
3. *(20s)* Show the protocol: hash-sealed 2023–25 window, weights frozen
   with SHA-256 two days before the one-shot, a causality check that
   perturbs the future and demands bit-identical history, and a CI tripwire
   that fails if any code touches the sealed window early.
4. *(10s)* "Buy-and-hold beat every timing rule — published as-is. The
   deliverable isn't an edge; it's verdicts you can trust either way."

## The gauntlet

**Q: Would you trade this?**
No — and that's the design. Four mega-caps chosen in 2026 (selection bias
stated in the protocol, and it *favors* the benchmark my rules failed to
beat), long/flat only, linear costs, one period. The deliverable is the
harness. Anyone claiming alpha from this setup is exhibiting exactly the
failure the engine exists to catch.

**Q: Buy-and-hold won everything. So what did you actually build?**
The instrument that can *prove* that, instead of vibing it. "Timing rules
lose to passive after costs" is folklore until you have paired
block-bootstrap CIs on a sealed window — then it's [−1.43, −0.04] and
[−2.31, −0.57]. Negative results from a trustworthy instrument are the
product. Same doctrine as my other projects: the verified component owns
the verdict.

**Q: Your LSTM is a strawman — nobody serious predicts price levels.**
That's precisely why it's the subject: it is *the* most-built student
project, and its spec was pinned in the pre-registration **before
training** so no one — including me — could quietly weaken it. Two
findings survive any strawman objection: the leak quantification (same
model, only the scaler differs: ×1.3–4.6) and the lag-alignment mechanics.
A returns-based model with real features is the natural next tenant; the
point of building the harness first is that it's ready to judge one.

**Q: "Not separable" is just an underpowered null.**
Acknowledged in the protocol *before* the run (§5: N=752 limits power; the
exhibit's force is the mechanics plus the leak, not the null alone). And
the design attacks power the right way: paired resampling cancels common
market noise — demonstrated >10× tighter CIs than solo intervals. Note the
same machinery had no trouble separating three other comparisons.

**Q: Why block length 21? Why min-max scaling? Why 10 bps?**
Monthly-scale dependence; the tutorial-standard preprocessing (the point
of the exhibit); a mid-range India-realistic cost with pre-committed
sensitivity at {0, 5, 25}. All frozen ex-ante. Varying them post-hoc on
the spent window would be exactly the sin the protocol forbids — they're
listed as future work on a *fresh* window instead.

**Q: What would it take for you to trust a positive result?**
A selection-bias-free universe fixed ex-ante, shorts and realistic
impact/borrow costs, walk-forward refitting, robustness across block
lengths and cost grids, and a paper-trading period — each individually
testable *because* the harness exists. That checklist is the honest answer
to "when is a backtest believable."

**Q: What's the data science here beyond finance?**
Leakage prevention made mechanical (purge gaps; perturb-the-future
bit-identity tests; scaler-fit-on-train quantified at ×1.3–4.6), inference
on dependent data (block bootstrap), paired experimental design,
pre-registration against overfitting-by-iteration, and metric-vs-utility
separation (great RMSE, useless signal). Every one transfers to any ML
system with temporal data.

## The three-project story (one breath)

Incremental: causal ML — measure the *increment*, not the correlation.
Entitled: LLM systems — the model may talk, a verified component owns the
money. Hindsight: statistical rigor — an evaluation you can't fool,
proven on the most fooling-prone task there is. One doctrine throughout:
**verified components, pre-registered evaluation, honest negatives.**
