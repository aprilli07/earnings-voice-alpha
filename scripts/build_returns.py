"""Build data/processed/returns.parquet (one row per call) and ar_path.parquet."""

import numpy as np
import pandas as pd
from tqdm import tqdm

from eva.config import load_config
from eva.market.events import day0_position, match_calls_to_earnings
from eva.market.returns import event_returns, realized_vol, returns_wide, sue


def main() -> None:
    cfg = load_config()
    m, out = cfg.market, cfg.paths.processed
    idx = pd.read_parquet(out / "call_index.parquet")
    factors = pd.read_parquet(out / "factors.parquet")
    prices = pd.read_parquet(out / "prices.parquet")
    earnings = pd.read_parquet(out / "earnings.parquet")

    calendar = factors.loc[str(m.price_start) : str(m.price_end)].index
    factors = factors.loc[calendar]
    rets = returns_wide(prices, calendar)
    close = prices.pivot(index="date", columns="ticker", values="close").reindex(calendar)

    calls = idx[idx["in_sample"]].copy()
    calls = match_calls_to_earnings(calls, earnings, m.match_max_days)

    rows, paths = [], []
    for c in tqdm(calls.itertuples(index=False), total=len(calls), desc="events"):
        base = {"call_id": c.call_id, "ticker": c.ticker, "call_date": c.call_date,
                "earnings_ts": c.earnings_ts, "gap_days": c.gap_days, "timing": c.timing,
                "eps_estimate": c.eps_estimate, "eps_actual": c.eps_actual,
                "has_prices": c.ticker in rets.columns}
        pos = day0_position(calendar, c.call_date, c.earnings_ts, c.timing)
        base["day0"] = calendar[pos] if pos < len(calendar) else pd.NaT
        if not base["has_prices"] or pos >= len(calendar):
            rows.append(base)
            continue

        r = rets[c.ticker].to_numpy()
        stats, path = event_returns(r, factors, pos, cfg.event_windows,
                                    m.estimation_window, m.min_estimation_obs)
        lag = pos - m.sue_price_lag
        price = close[c.ticker].iloc[lag] if lag >= 0 else np.nan
        base.update(stats, price_lag=price, sue=sue(c.eps_actual, c.eps_estimate, price),
                    vol_pre=realized_vol(r, pos, (-60, -6)),
                    vol_post=realized_vol(r, pos, (2, 21)))
        rows.append(base)
        paths.append(path.assign(call_id=c.call_id))

    res = pd.DataFrame(rows)
    res.to_parquet(out / "returns.parquet", index=False)
    pd.concat(paths, ignore_index=True).to_parquet(out / "ar_path.parquet", index=False)

    print(f"calls: {len(res)}")
    print(f"  with prices:           {int(res['has_prices'].sum())}")
    print(f"  matched to earnings:   {int(res['earnings_ts'].notna().sum())}")
    print(f"  with SUE:              {int(res['sue'].notna().sum())}")
    print(f"  with CAR_ff[2,60]:     {int(res['car_ff_2_60'].notna().sum())}")
    print(f"  with post-call vol:    {int(res['vol_post'].notna().sum())}")


if __name__ == "__main__":
    main()
