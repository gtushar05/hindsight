"""Data loading with integrity reporting — Hindsight's ground floor.

Policy (decided from inspecting the vendored data, recorded in
data/MANIFEST.json, and enforced here):
- FATAL problems raise: schema mismatch, duplicate dates, any missing or
  non-positive Close. Close drives every return in this project; a bad
  Close is a bad backtest.
- RECORDED problems don't mutate data: OHLC bad ticks and missing cells
  are reported in the IntegrityReport, never silently 'fixed' — that is
  how lookahead and survivorship stories start. (The current vendored
  snapshot has zero of either; the machinery stays because data changes.)
- Calendars are PER-TICKER in principle; the current snapshot's four
  calendars are verified identical by test. Cross-sectional operations
  still align explicitly (see common_calendar), never assume.

The dev/OOS boundary is frozen in PREREGISTRATION.md before any model
exists. split_dev_oos is the only sanctioned way to touch the data:
everything before OOS_START is the development window; everything from
OOS_START on is sealed until the one-shot Day-6 evaluation.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
VENDOR = ROOT / "data" / "vendor"
TICKERS = ["AAPL", "JNJ", "JPM", "XOM"]
SCHEMA = ["Date", "Open", "High", "Low", "Close", "Volume", "Name"]

# ---- FROZEN by PREREGISTRATION.md — do not change after Day 1 ----
OOS_START = pd.Timestamp("2023-01-01")


@dataclass
class IntegrityReport:
    ticker: str
    rows: int
    start: str
    end: str
    missing_cells: dict = field(default_factory=dict)   # column -> count
    ohlc_violation_dates: list = field(default_factory=list)
    max_calendar_gap_days: int = 0


def _path(ticker: str) -> Path:
    return VENDOR / f"{ticker}_2010-01-01_to_2026-01-01.csv"


def load_ticker(ticker: str) -> tuple[pd.DataFrame, IntegrityReport]:
    df = pd.read_csv(_path(ticker), parse_dates=["Date"])
    if list(df.columns) != SCHEMA:
        raise ValueError(f"{ticker}: schema {list(df.columns)} != {SCHEMA}")
    df = df.sort_values("Date").reset_index(drop=True)
    if df.Date.duplicated().any():
        raise ValueError(f"{ticker}: duplicate dates")
    if df.Close.isna().any() or (df.Close <= 0).any():
        raise ValueError(f"{ticker}: missing or non-positive Close")

    v = df.dropna(subset=["Open", "High", "Low", "Close"])
    bad = v[(v.High < v.Low) | (v.High < v.Open) | (v.High < v.Close)
            | (v.Low > v.Open) | (v.Low > v.Close)]
    report = IntegrityReport(
        ticker=ticker, rows=len(df),
        start=df.Date.min().date().isoformat(),
        end=df.Date.max().date().isoformat(),
        missing_cells={c: int(df[c].isna().sum()) for c in SCHEMA
                       if df[c].isna().sum()},
        ohlc_violation_dates=[d.date().isoformat() for d in bad.Date],
        max_calendar_gap_days=int(df.Date.diff().dt.days.max()),
    )
    return df, report


def load_all() -> tuple[dict[str, pd.DataFrame], list[IntegrityReport]]:
    frames, reports = {}, []
    for t in TICKERS:
        df, rep = load_ticker(t)
        frames[t] = df
        reports.append(rep)
    return frames, reports


def common_calendar(frames: dict[str, pd.DataFrame]) -> pd.DatetimeIndex:
    """Explicit intersection of per-ticker calendars — the only sanctioned
    way to do cross-sectional alignment."""
    dates = None
    for df in frames.values():
        s = set(df.Date)
        dates = s if dates is None else dates & s
    return pd.DatetimeIndex(sorted(dates))


def split_dev_oos(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Development window vs the sealed out-of-sample window.

    The OOS half is TOUCHED EXACTLY ONCE, on Day 6, per PREREGISTRATION.md.
    Nothing in dev tooling may read it before then (its frozen hash is the
    enforcement — see oos_slice_hash and tests/test_data.py)."""
    dev = df[df.Date < OOS_START].reset_index(drop=True)
    oos = df[df.Date >= OOS_START].reset_index(drop=True)
    return dev, oos


def oos_slice_hash(ticker: str) -> str:
    """SHA-256 of the RAW text lines of the OOS slice (header + every line
    dated >= OOS_START), byte-exact from the vendored file — immune to
    float-repr drift, so the frozen value in PREREGISTRATION.md is
    reproducible on any platform."""
    lines = _path(ticker).read_text().splitlines()
    keep = [lines[0]] + [ln for ln in lines[1:]
                         if ln[:10] >= OOS_START.date().isoformat()]
    return hashlib.sha256(("\n".join(keep) + "\n").encode()).hexdigest()


def file_sha256(ticker: str) -> str:
    return hashlib.sha256(_path(ticker).read_bytes()).hexdigest()
