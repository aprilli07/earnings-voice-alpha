"""Earnings dates, EPS estimates and actuals from Yahoo Finance.

Each row's timestamp also tells us when results came out: ~16:00 ET means after the
close, ~06:00-08:00 means before the open. This replaces the unknown call time in MAEC.
"""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import yfinance as yf
from tqdm import tqdm

from eva.market.prices import to_yahoo

COLUMNS = ["ticker", "earnings_ts", "eps_estimate", "eps_actual"]


def fetch_earnings(ticker: str, limit: int = 100) -> pd.DataFrame:
    df = yf.Ticker(to_yahoo(ticker)).get_earnings_dates(limit=limit)
    if df is None or df.empty:
        return pd.DataFrame(columns=COLUMNS)
    df = df.reset_index().rename(
        columns={"Earnings Date": "earnings_ts", "EPS Estimate": "eps_estimate",
                 "Reported EPS": "eps_actual"}
    )
    # Keep New York wall-clock time; drop the tz so parquet stays simple.
    df["earnings_ts"] = (
        pd.to_datetime(df["earnings_ts"]).dt.tz_convert("America/New_York").dt.tz_localize(None)
    )
    df["ticker"] = ticker
    return df[COLUMNS]


def download_earnings(tickers: list[str], cache_dir: Path, pause: float = 0.4) -> pd.DataFrame:
    """One cached parquet per ticker, so an interrupted run resumes where it stopped."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    failed = []
    for t in tqdm(sorted(set(tickers)), desc="earnings"):
        path = cache_dir / f"{t}.parquet"
        if path.exists():
            continue
        try:
            df = fetch_earnings(t)
        except Exception:  # delisted or unknown symbol
            df = pd.DataFrame(columns=COLUMNS)
            failed.append(t)
        df.to_parquet(path, index=False)
        time.sleep(pause)
    if failed:
        print(f"{len(failed)} tickers had no earnings data")
    parts = [pd.read_parquet(p) for p in sorted(cache_dir.glob("*.parquet"))]
    return pd.concat([p for p in parts if len(p)], ignore_index=True)
