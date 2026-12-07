"""Match calls to earnings releases and find each call's event day (day 0).

Day 0 is the first trading session in which both the earnings release and the call are
public:
- release before the open (bmo) or during market hours (dmh): day 0 = release date
- release after the close (amc): day 0 = next trading day
- no match or unknown time: assume after the close (day 0 = next trading day after the call).
  This can only push day 0 later, never earlier, so it can't leak future information.
"""

from __future__ import annotations

from datetime import time

import numpy as np
import pandas as pd


def classify_timing(ts: pd.Timestamp) -> str:
    if pd.isna(ts):
        return "unknown"
    t = ts.time()
    if t == time(0, 0):  # Yahoo uses midnight when the time is not known
        return "unknown"
    if t < time(9, 30):
        return "bmo"
    if t >= time(16, 0):
        return "amc"
    return "dmh"


def match_calls_to_earnings(
    calls: pd.DataFrame, earnings: pd.DataFrame, max_days: int
) -> pd.DataFrame:
    """Attach the closest Yahoo earnings row within max_days of each call date.

    A match also confirms the ticker still points to the same company (tickers get reused).
    """
    e = earnings.dropna(subset=["earnings_ts"]).copy()
    e["earnings_date"] = e["earnings_ts"].dt.normalize()
    m = calls[["call_id", "ticker", "call_date"]].merge(e, on="ticker", how="inner")
    m["gap_days"] = (m["earnings_date"] - m["call_date"]).dt.days
    m = m[m["gap_days"].abs() <= max_days]
    # Closest first; on ties prefer a release on or before the call date.
    m = m.assign(_abs=m["gap_days"].abs(), _after=m["gap_days"] > 0)
    m = m.sort_values(["call_id", "_abs", "_after"]).drop_duplicates("call_id")
    out = calls.merge(
        m[["call_id", "earnings_ts", "eps_estimate", "eps_actual", "gap_days"]],
        on="call_id", how="left",
    )
    out["timing"] = out["earnings_ts"].map(classify_timing)
    return out


def day0_position(
    calendar: pd.DatetimeIndex, call_date: pd.Timestamp,
    earnings_ts: pd.Timestamp | None, timing: str,
) -> int:
    """Index into `calendar` (sorted trading days) of the event day."""
    release_date = call_date if pd.isna(earnings_ts) else earnings_ts.normalize()
    side = "left" if timing in ("bmo", "dmh") else "right"
    release_pos = int(np.searchsorted(calendar.values, np.datetime64(release_date), side=side))
    call_pos = int(np.searchsorted(calendar.values, np.datetime64(call_date), side="left"))
    return max(release_pos, call_pos)
