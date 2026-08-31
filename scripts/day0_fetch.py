"""One-off snapshot fetch (Day 1) from the HF dataset
paperswithbacktest/Stocks-Daily-Price (public, ungated), pinned to a
revision sha for provenance. Vendored output is then hash-frozen.

Adjustment: 'adj_close' is split+dividend adjusted. We emit Close=adj_close
and back-adjust O/H/L by the per-row factor adj_close/close so the OHLC
row stays internally consistent; Volume is unadjusted (documented).
"""
import duckdb
from pathlib import Path

REVISION = "80e9105e15e86e907cd994a306d3f89ea3793505"
TICKERS = ["AAPL", "JPM", "XOM", "JNJ"]  # SPY dropped: publisher ETF dataset is gated
BASE = ("https://huggingface.co/datasets/paperswithbacktest/"
        f"Stocks-Daily-Price/resolve/{REVISION}/data")
SHARDS = [f"{BASE}/train-0000{i}-of-00004.parquet" for i in range(4)]
OUT = Path(__file__).resolve().parents[1] / "data" / "vendor"

con = duckdb.connect()
con.execute("INSTALL httpfs; LOAD httpfs;")
import certifi
con.execute(f"SET ca_cert_file='{certifi.where()}';")
q = f"""
SELECT symbol, date,
       round(open  * adj_close / close, 4) AS Open,
       round(high  * adj_close / close, 4) AS High,
       round(low   * adj_close / close, 4) AS Low,
       round(adj_close, 4)                 AS Close,
       volume                              AS Volume
FROM read_parquet({SHARDS!r})
WHERE symbol IN {tuple(TICKERS)!r}
  AND date >= '2010-01-01' AND date <= '2025-12-31'
  AND close > 0 AND adj_close > 0
ORDER BY symbol, date
"""
df = con.execute(q).fetchdf()
for t in TICKERS:
    sub = df[df.symbol == t].copy()
    sub["Name"] = t
    sub = sub.rename(columns={"date": "Date"})[
        ["Date", "Open", "High", "Low", "Close", "Volume", "Name"]]
    f = OUT / f"{t}_2010-01-01_to_2026-01-01.csv"
    sub.to_csv(f, index=False)
    print(t, len(sub), sub.Date.iloc[0], "->", sub.Date.iloc[-1], flush=True)
