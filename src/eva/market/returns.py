"""Abnormal returns and earnings surprise around each call.

Two benchmarks:
- market-adjusted:  AR = r - (mkt_rf + rf)
- factor-adjusted:  AR = r - rf - beta' f, with betas on Fama-French 5 + momentum estimated
  by OLS on trading days [-250, -30] relative to day 0 (no intercept in the prediction).
CAR over a window is the sum of daily ARs; it is missing if any day in the window is missing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FACTORS = ["mkt_rf", "smb", "hml", "rmw", "cma", "mom"]


def returns_wide(prices: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """Daily simple returns (date x ticker) on the trading calendar."""
    px = prices.pivot(index="date", columns="ticker", values="adj_close").reindex(calendar)
    return px.pct_change(fill_method=None)


def estimate_betas(y: np.ndarray, X: np.ndarray, min_obs: int) -> tuple[np.ndarray | None, int]:
    ok = ~np.isnan(y) & ~np.isnan(X).any(axis=1)
    n = int(ok.sum())
    if n < min_obs:
        return None, n
    A = np.column_stack([np.ones(n), X[ok]])
    coef, *_ = np.linalg.lstsq(A, y[ok], rcond=None)
    return coef[1:], n


def car(ar: np.ndarray, pos: int, window: tuple[int, int]) -> float:
    lo, hi = pos + window[0], pos + window[1]
    if lo < 0 or hi >= len(ar):
        return np.nan
    seg = ar[lo : hi + 1]
    return float(seg.sum()) if not np.isnan(seg).any() else np.nan


def event_returns(
    r: np.ndarray, factors: pd.DataFrame, pos: int, windows: list[tuple[int, int]],
    est: tuple[int, int], min_obs: int, path: tuple[int, int] = (-5, 60),
) -> tuple[dict, pd.DataFrame]:
    """r is the stock's daily return aligned to factors.index; pos is day 0."""
    F = factors[FACTORS].to_numpy()
    rf = factors["rf"].to_numpy()
    ar_mkt = r - (factors["mkt_rf"].to_numpy() + rf)

    lo, hi = max(pos + est[0], 0), max(pos + est[1], 0)
    betas, n_est = estimate_betas(r[lo : hi + 1] - rf[lo : hi + 1], F[lo : hi + 1], min_obs)
    ar_ff = r - rf - F @ betas if betas is not None else np.full_like(r, np.nan)

    row = {"n_est_obs": n_est, "beta_mkt": betas[0] if betas is not None else np.nan}
    for w in windows:
        tag = f"{w[0]}_{w[1]}"
        row[f"car_mkt_{tag}"] = car(ar_mkt, pos, w)
        row[f"car_ff_{tag}"] = car(ar_ff, pos, w)

    days = np.arange(path[0], path[1] + 1)
    idx = pos + days
    valid = (idx >= 0) & (idx < len(r))
    p = pd.DataFrame({"day": days, "ar_mkt": np.nan, "ar_ff": np.nan})
    p.loc[valid, "ar_mkt"] = ar_mkt[idx[valid]]
    p.loc[valid, "ar_ff"] = ar_ff[idx[valid]]
    return row, p


def sue(eps_actual: float, eps_estimate: float, price: float) -> float:
    """Standardized unexpected earnings: analyst surprise scaled by share price."""
    if any(pd.isna(x) for x in (eps_actual, eps_estimate, price)) or price <= 0:
        return np.nan
    return (eps_actual - eps_estimate) / price


def realized_vol(r: np.ndarray, pos: int, window: tuple[int, int],
                 min_frac: float = 0.8) -> float:
    """Std. of daily returns over [pos+lo, pos+hi]; needs min_frac of days present."""
    lo, hi = pos + window[0], pos + window[1]
    if lo < 0 or hi >= len(r):
        return np.nan
    seg = r[lo : hi + 1]
    ok = seg[~np.isnan(seg)]
    return float(ok.std(ddof=1)) if len(ok) >= min_frac * len(seg) else np.nan
