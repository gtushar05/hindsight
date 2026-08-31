"""Freeze-integrity tests (Day 5): the artifacts the one-shot Day-6 runner
depends on cannot drift silently."""

import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def test_frozen_lstm_weights_match_day4_report():
    day4 = json.loads((ROOT / "reports" / "day4_lstm_dev.json").read_text())
    for t, info in day4["frozen_models"].items():
        p = ROOT / "models" / f"{t}_lstm.pt"
        assert hashlib.sha256(p.read_bytes()).hexdigest() == info["sha256"], t
        sc = json.loads((ROOT / "models" / f"{t}_scaler.json").read_text())
        assert sc["lo"] < sc["hi"]


def test_frozen_momentum_k_is_valid_and_from_the_grid():
    params = json.loads((ROOT / "data" / "FROZEN_PARAMS.json").read_text())
    assert params["momentum_k"] in (63, 126, 252)
    assert set(map(int, params["candidates"])) == {63, 126, 252}


def test_day6_runner_is_committed_before_day6():
    """The analysis-code freeze: the runner exists now; whether it has RUN
    is visible by its report's existence (must not predate the Day-6 tag)."""
    assert (ROOT / "scripts" / "day6_oos.py").exists()
