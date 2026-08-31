"""Day 1: stamp the vendored data with provenance + freeze the OOS hashes.

Writes data/MANIFEST.json (file hashes, source chain, known issues found by
inspection) and data/PREREG_HASHES.json (the frozen OOS slice hashes and
row counts that PREREGISTRATION.md cites and tests enforce).

NOTE: this script is run ONCE on Day 1. Re-running it against modified
vendor files would silently re-freeze new hashes — which is why
tests/test_data.py pins the frozen values independently: any drift between
vendor files, the JSON stamps, and the committed test expectations fails CI.
"""

import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hindsight.data import (TICKERS, OOS_START, load_all, split_dev_oos,
                            file_sha256, oos_slice_hash)

frames, reports = load_all()

manifest = {
    "vendored": date.today().isoformat(),
    "source_chain": [
        "HF dataset paperswithbacktest/Stocks-Daily-Price @ revision "
        "80e9105e15e86e907cd994a306d3f89ea3793505 (public, pulled via "
        "huggingface_hub; extracted with DuckDB by scripts/day0_fetch.py)",
        "that dataset's own upstream aggregation of US daily equity prices",
    ],
    "adjustment": "Close = adj_close (split AND dividend adjusted). Open/"
                  "High/Low back-adjusted by the per-row factor "
                  "adj_close/close. Volume unadjusted.",
    "known_issues": [
        "universe of 4 mega-caps chosen in 2026 -> selection/survivorship "
        "bias; results are method demonstrations, not investable claims "
        "(bias direction: strengthens the buy-and-hold benchmark)",
        "SPY benchmark dropped: the publisher's ETFs dataset is gated; the "
        "passive benchmark is equal-weight buy-and-hold of the SAME four "
        "names — the cleaner same-assets comparison anyway",
        "upstream aggregator is trusted at pinned revision; sanity-gated "
        "by tests (no |daily return| > 30% -> no missed split artifacts; "
        "zero OHLC violations; zero missing cells in this snapshot)",
        "volume is unadjusted for splits",
    ],
    "files": {},
}
for t, rep in zip(TICKERS, reports):
    manifest["files"][t] = {
        "file": f"{t}_2010-01-01_to_2026-01-01.csv",
        "sha256": file_sha256(t),
        "rows": rep.rows, "start": rep.start, "end": rep.end,
        "missing_cells": rep.missing_cells,
        "ohlc_violation_dates": rep.ohlc_violation_dates,
    }

prereg = {"oos_start": OOS_START.date().isoformat(), "tickers": {}}
for t in TICKERS:
    dev, oos = split_dev_oos(frames[t])
    prereg["tickers"][t] = {
        "oos_slice_sha256": oos_slice_hash(t),
        "dev_rows": len(dev), "oos_rows": len(oos),
        "dev_end": dev.Date.max().date().isoformat(),
        "oos_first": oos.Date.min().date().isoformat(),
        "oos_last": oos.Date.max().date().isoformat(),
    }

(ROOT / "data" / "MANIFEST.json").write_text(json.dumps(manifest, indent=2))
(ROOT / "data" / "PREREG_HASHES.json").write_text(json.dumps(prereg, indent=2))
print("MANIFEST.json + PREREG_HASHES.json written")
for t, info in prereg["tickers"].items():
    print(f"  {t}: dev {info['dev_rows']} rows -> {info['dev_end']} | "
          f"oos {info['oos_rows']} rows {info['oos_first']}..{info['oos_last']} | "
          f"oos sha256 {info['oos_slice_sha256'][:16]}…")
