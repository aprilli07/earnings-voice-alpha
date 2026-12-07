"""Daily prices from Yahoo Finance, downloaded in resumable batches."""

from __future__ import annotations

import time
from datetime import date
from pathlib import Path

import pandas as pd
import yfinance as yf
from tqdm import tqdm


def to_yahoo(ticker: str) -> str:
    """Class shares use '-' on Yahoo (BRK.B -> BRK-B)."""
    return ticker.replace(".", "-")


def download_prices(
    tickers: list[str], start: date, end: date, cache_dir: Path, batch_size: int = 100
) -> pd.DataFrame:
    """Return long prices: date, ticker, close (split-adjusted), adj_close (split + dividend)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    tickers = sorted(set(tickers))
    batches = [tickers[i : i + batch_size] for i in range(0, len(tickers), batch_size)]

    for n, batch in enumerate(tqdm(batches, desc="prices")):
        path = cache_dir / f"batch_{n:03d}.parquet"
        if path.exists():
            continue
        ymap = {to_yahoo(t): t for t in batch}
        raw = yf.download(
            list(ymap), start=start, end=end, auto_adjust=False,
            progress=False, threads=True,
        )
        if raw.empty:
            pd.DataFrame(columns=["date", "ticker", "close", "adj_close"]).to_parquet(path)
            continue
        long = (
            raw[["Close", "Adj Close"]]
            .stack(level="Ticker", future_stack=True)
            .reset_index()
            .rename(columns={"Date": "date", "Ticker": "ticker",
                             "Close": "close", "Adj Close": "adj_close"})
            .dropna(subset=["adj_close"])
        )
        long["ticker"] = long["ticker"].map(ymap)
        long.to_parquet(path, index=False)

    # Batch requests sometimes fail for live tickers (rate limits). Retry those one by one;
    # tickers that still fail are genuinely gone from Yahoo (delisted, acquired, renamed).
    retry_path = cache_dir / "retry.parquet"
    if not retry_path.exists():
        have = set().union(*(set(pd.read_parquet(p)["ticker"])
                             for p in cache_dir.glob("batch_*.parquet")))
        recovered = []
        for t in tqdm(sorted(set(tickers) - have), desc="retry"):
            raw = yf.download(to_yahoo(t), start=start, end=end, auto_adjust=False,
                              progress=False, multi_level_index=False)
            time.sleep(0.3)
            if raw.empty:
                continue
            recovered.append(
                raw[["Close", "Adj Close"]].reset_index()
                .rename(columns={"Date": "date", "Close": "close", "Adj Close": "adj_close"})
                .assign(ticker=t).dropna(subset=["adj_close"])
            )
        cols = ["date", "close", "adj_close", "ticker"]
        (pd.concat(recovered, ignore_index=True) if recovered
         else pd.DataFrame(columns=cols)).to_parquet(retry_path, index=False)

    files = sorted(cache_dir.glob("batch_*.parquet")) + [retry_path]
    parts = [pd.read_parquet(p) for p in files]
    out = pd.concat([p for p in parts if len(p)], ignore_index=True)
    out["date"] = pd.to_datetime(out["date"]).dt.tz_localize(None)
    return out.sort_values(["ticker", "date"]).reset_index(drop=True)
