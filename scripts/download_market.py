"""Download factors, prices and earnings for every in-sample ticker (resumable)."""

import pandas as pd

from eva.config import load_config
from eva.market.earnings import download_earnings
from eva.market.factors import download_factors, load_factors
from eva.market.prices import download_prices


def main() -> None:
    cfg = load_config()
    raw, out = cfg.paths.raw, cfg.paths.processed
    idx = pd.read_parquet(out / "call_index.parquet")
    tickers = sorted(idx.loc[idx["in_sample"], "ticker"].dropna().unique())
    print(f"{len(tickers)} tickers")

    download_factors(raw / "ff")
    factors = load_factors(raw / "ff")
    factors.to_parquet(out / "factors.parquet")
    print(f"factors: {factors.index.min().date()} to {factors.index.max().date()}")

    prices = download_prices(tickers, cfg.market.price_start, cfg.market.price_end, raw / "prices")
    prices.to_parquet(out / "prices.parquet", index=False)
    print(f"prices: {prices['ticker'].nunique()} / {len(tickers)} tickers found")

    earnings = download_earnings(tickers, raw / "earnings")
    earnings.to_parquet(out / "earnings.parquet", index=False)
    print(f"earnings: {earnings['ticker'].nunique()} / {len(tickers)} tickers found")


if __name__ == "__main__":
    main()
