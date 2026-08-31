"""Day-4 LSTM tests. torch-gated (CI skips; runs locally).

The guarantees under test are the leakage-relevant ones: window alignment,
scaler-fit-on-train-only, seeded determinism, and — the one that matters —
predictions at t are unchanged when the future is perturbed (causality with
frozen weights, checked mechanically like every strategy)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hindsight.lstm import (WINDOW, fit_scaler, make_windows, train_lstm,
                            predict_next_close, positions_from_predictions,
                            exhibit_metrics)


def series(vals):
    return pd.Series(vals, index=pd.date_range("2015-01-01",
                     periods=len(vals), freq="B"), dtype=float)


RNG = np.random.default_rng(0)
CLOSE = series(100 * np.cumprod(1 + RNG.normal(0.0003, 0.01, 240)))


def tiny_model():
    return train_lstm(CLOSE.iloc[:150], epochs=2)


def test_windows_align():
    scaled = np.arange(70, dtype=float)
    X, y = make_windows(scaled, window=60)
    assert X.shape == (10, 60, 1) and y.shape == (10,)
    assert y[0] == 60.0 and X[0, -1, 0] == 59.0     # y is the NEXT value
    with pytest.raises(ValueError):
        make_windows(np.arange(60, dtype=float), window=60)


def test_scaler_fit_on_train_only():
    lo, hi = fit_scaler(CLOSE.iloc[:150])
    assert lo == CLOSE.iloc[:150].min() and hi == CLOSE.iloc[:150].max()
    with pytest.raises(ValueError):
        fit_scaler(series([5.0, 5.0, 5.0]))


def test_training_is_deterministic():
    m1, s1 = tiny_model()
    m2, s2 = tiny_model()
    assert s1 == s2
    p1 = predict_next_close(m1, s1, CLOSE)
    p2 = predict_next_close(m2, s2, CLOSE)
    assert p1.equals(p2)


def test_prediction_index_is_decision_day():
    m, s = tiny_model()
    pred = predict_next_close(m, s, CLOSE)
    assert pred.index[0] == CLOSE.index[WINDOW - 1]
    assert pred.index[-1] == CLOSE.index[-2]         # last t predicts final day


def test_frozen_model_predictions_are_causal():
    """Perturb every close AFTER day t: predictions up to t bit-identical."""
    m, s = tiny_model()
    base = predict_next_close(m, s, CLOSE)
    at = 200
    bumped = CLOSE.copy()
    bumped.iloc[at + 1:] *= 1.5
    after = predict_next_close(m, s, bumped)
    cut = CLOSE.index[at]
    assert base[base.index <= cut].equals(after[after.index <= cut])


def test_positions_rule_and_flat_prefix():
    m, s = tiny_model()
    pred = predict_next_close(m, s, CLOSE)
    p = positions_from_predictions(pred, CLOSE)
    assert p.index.equals(CLOSE.index)
    assert (p.iloc[:WINDOW - 1] == 0).all()          # before first prediction
    t = pred.index[5]
    assert p[t] == int(pred[t] > CLOSE[t])


def test_exhibit_metrics_on_constructed_predictions():
    close = CLOSE
    idx = close.index[WINDOW - 1:-1]
    lagged = pd.Series(close.reindex(idx).values, index=idx)   # pred == C_t
    ex = exhibit_metrics(lagged, close)
    assert ex["rmse_lstm"] == pytest.approx(ex["rmse_naive_lag"])
    assert ex["mae_pred_vs_today"] == pytest.approx(0.0)
    # pred==C_t -> predicted returns identically 0 -> correlation undefined
    assert np.isnan(ex["corr_pred_vs_realized_return"])
    perfect = pd.Series(close.shift(-1).reindex(idx).values, index=idx)
    ex2 = exhibit_metrics(perfect, close)
    assert ex2["rmse_lstm"] == pytest.approx(0.0)
    assert ex2["corr_pred_vs_realized_return"] == pytest.approx(1.0)
