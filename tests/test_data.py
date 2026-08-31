"""Day-1 tests: the vendored data is exactly what the manifest says, the
loader's policy holds, and the pre-registered OOS slice is byte-frozen.
If any of these fail, someone touched the data — or re-ran the freeze."""

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hindsight.data import (TICKERS, OOS_START, load_ticker, load_all,
                            common_calendar, split_dev_oos, file_sha256,
                            oos_slice_hash)

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((ROOT / "data" / "MANIFEST.json").read_text())
PREREG = json.loads((ROOT / "data" / "PREREG_HASHES.json").read_text())

# frozen expectations, committed INDEPENDENTLY of the stamp files so a
# re-run of day1_vendor.py against altered data cannot silently re-freeze
FROZEN_OOS_START = "2023-01-01"
FROZEN_ROWS, FROZEN_DEV, FROZEN_OOS = 4024, 3272, 752
FROZEN_SPAN = ("2010-01-04", "2025-12-31")
FROZEN_OOS_SPAN = ("2023-01-03", "2025-12-31")


# ------------------------------------------------------------- provenance
def test_vendored_files_match_manifest_hashes():
    for t in TICKERS:
        assert file_sha256(t) == MANIFEST["files"][t]["sha256"], t


def test_oos_slices_match_frozen_hashes():
    for t in TICKERS:
        assert oos_slice_hash(t) == PREREG["tickers"][t]["oos_slice_sha256"], t


def test_freeze_is_not_self_referential():
    """The stamps must agree with expectations committed in THIS file —
    re-running the vendor script on altered data can't re-freeze silently."""
    assert PREREG["oos_start"] == FROZEN_OOS_START
    assert OOS_START == pd.Timestamp(FROZEN_OOS_START)
    for t in TICKERS:
        info = PREREG["tickers"][t]
        assert (info["dev_rows"], info["oos_rows"]) == (FROZEN_DEV, FROZEN_OOS)
        assert info["oos_first"] == FROZEN_OOS_SPAN[0]
        assert info["oos_last"] == FROZEN_OOS_SPAN[1]
        assert MANIFEST["files"][t]["rows"] == FROZEN_ROWS


# ------------------------------------------------------------------ loader
def test_all_tickers_load_clean():
    frames, reports = load_all()
    for t, rep in zip(TICKERS, reports):
        assert rep.rows == FROZEN_ROWS
        assert (rep.start, rep.end) == FROZEN_SPAN
        assert frames[t].Date.is_monotonic_increasing
        # this snapshot is clean; any new quirk must arrive via a reviewed
        # re-vendor, not silently
        assert rep.missing_cells == {}
        assert rep.ohlc_violation_dates == []
        assert rep.max_calendar_gap_days <= 5


def test_no_split_artifacts():
    """Upstream-aggregator sanity gate: a missed split shows up as a ±50%
    'return' in adjusted data. Nothing beyond ±30% may exist."""
    frames, _ = load_all()
    for t, df in frames.items():
        assert df.Close.pct_change().abs().max() < 0.30, t


def test_bad_close_is_fatal(tmp_path, monkeypatch):
    src = ROOT / "data" / "vendor" / f"{TICKERS[0]}_2010-01-01_to_2026-01-01.csv"
    lines = src.read_text().splitlines()
    parts = lines[1].split(",")
    parts[4] = ""                                   # blank out a Close
    (tmp_path / src.name).write_text("\n".join([lines[0], ",".join(parts)]
                                               + lines[2:]) + "\n")
    monkeypatch.setattr("hindsight.data.VENDOR", tmp_path)
    with pytest.raises(ValueError, match="Close"):
        load_ticker(TICKERS[0])


def test_duplicate_dates_are_fatal(tmp_path, monkeypatch):
    src = ROOT / "data" / "vendor" / f"{TICKERS[0]}_2010-01-01_to_2026-01-01.csv"
    lines = src.read_text().splitlines()
    (tmp_path / src.name).write_text("\n".join(lines + [lines[1]]) + "\n")
    monkeypatch.setattr("hindsight.data.VENDOR", tmp_path)
    with pytest.raises(ValueError, match="duplicate"):
        load_ticker(TICKERS[0])


# ---------------------------------------------------------------- calendar
def test_calendars_identical_and_intersection_total():
    frames, _ = load_all()
    cal = common_calendar(frames)
    assert len(cal) == FROZEN_ROWS
    for df in frames.values():
        assert len(df) == len(cal)


# ------------------------------------------------------------- dev/oos split
def test_split_respects_frozen_boundary():
    frames, _ = load_all()
    for t in TICKERS:
        dev, oos = split_dev_oos(frames[t])
        assert (len(dev), len(oos)) == (FROZEN_DEV, FROZEN_OOS)
        assert dev.Date.max() < OOS_START <= oos.Date.min()
        assert len(dev) + len(oos) == len(frames[t])


# -------------------------------------------------------- one-shot tripwire
def test_no_src_module_touches_oos_before_day6():
    """Grep-level tripwire for the one-shot rule: until the Day-6 runner
    lands (whitelisted then), no src module besides data.py may reference
    the OOS boundary or the split function."""
    allowed = {"data.py", "day6_oos.py"}
    for p in (ROOT / "src" / "hindsight").glob("*.py"):
        if p.name in allowed or p.name == "__init__.py":
            continue
        body = p.read_text()
        assert "OOS_START" not in body and "split_dev_oos" not in body, \
            f"{p.name} references the sealed OOS boundary before Day 6"
