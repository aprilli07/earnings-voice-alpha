"""Week 3: build voice features, run the pre-registered tests (docs/HYPOTHESES.md)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from eva.config import ROOT, load_config
from eva.features.voice import (
    STRESS_FEATURES,
    call_features,
    filter_sentences,
    main_speaker_sentences,
    vocal_stress_index,
    vs_normal,
)

ALPHA = 0.05 / 3
PRIMARY = {
    "H1": ("log_vol_post", "log_vol_pre + abs_sue_w + beta_mkt", +1),
    "H2": ("car_ff_0_1", "C(sue_decile) + beta_mkt", -1),
    "H3": ("car_ff_2_60", "C(sue_decile) + beta_mkt", -1),
}


def build_features(sent: pd.DataFrame, calls: pd.DataFrame, main_only: bool) -> pd.DataFrame:
    s = filter_sentences(sent)
    if main_only:
        s = main_speaker_sentences(s)
    df = vs_normal(call_features(s), calls)
    df["vsi"] = vocal_stress_index(df)
    return df


def prepare(res: pd.DataFrame, feats: pd.DataFrame) -> pd.DataFrame:
    d = res.merge(feats.drop(columns=["ticker", "call_date"]), on="call_id")
    # Need history for "vs. normal", a VSI, stock outcomes, and an earnings surprise.
    d = d[(d["n_prior"] >= 1) & d["vsi"].notna() & d["car_ff_0_1"].notna()
          & d["vol_post"].notna() & d["sue"].notna()].copy()
    d["quarter"] = d["call_date"].dt.to_period("Q").astype(str)
    lo, hi = d["sue"].quantile([0.01, 0.99])
    d["sue_w"] = d["sue"].clip(lo, hi)
    d["abs_sue_w"] = d["sue_w"].abs()
    d["sue_decile"] = d.groupby("quarter")["sue_w"].transform(
        lambda x: pd.qcut(x.rank(method="first"), 10, labels=False) + 1 if x.notna().sum() >= 10
        else np.nan
    )
    d["log_vol_post"] = np.log(d["vol_post"].where(d["vol_post"] > 0))
    d["log_vol_pre"] = np.log(d["vol_pre"].where(d["vol_pre"] > 0))
    d["vsi_z"] = (d["vsi"] - d["vsi"].mean()) / d["vsi"].std()
    return d


def fit(d: pd.DataFrame, y: str, x: str, controls: str) -> dict:
    formula = f"{y} ~ {x} + {controls} + C(quarter)"
    cols = [y, x, "ticker", "quarter"] + [
        c for c in ["log_vol_pre", "abs_sue_w", "beta_mkt", "sue_decile"] if c in controls
    ]
    sub = d.dropna(subset=cols)
    m = smf.ols(formula, sub).fit(
        cov_type="cluster", cov_kwds={"groups": sub["ticker"].astype("category").cat.codes}
    )
    return {"coef": m.params[x], "se": m.bse[x], "t": m.tvalues[x], "p": m.pvalues[x],
            "n": int(m.nobs), "firms": sub["ticker"].nunique()}


def primary_table(d: pd.DataFrame, x: str = "vsi_z") -> pd.DataFrame:
    rows = {}
    for h, (y, controls, sign) in PRIMARY.items():
        r = fit(d, y, x, controls)
        r["predicted sign"] = "+" if sign > 0 else "−"
        r["sign matches"] = np.sign(r["coef"]) == sign
        r["significant (p < 0.0167)"] = r["p"] < ALPHA
        rows[f"{h}: {y}"] = r
    t = pd.DataFrame(rows).T
    for c in ["coef", "se"]:
        t[c] = t[c].astype(float).map(lambda v: f"{v:.4f}")
    t["t"] = t["t"].astype(float).round(2)
    t["p"] = t["p"].astype(float).round(4)
    return t


def tstat_grid(d: pd.DataFrame, regressors: list[str]) -> pd.DataFrame:
    out = {}
    for x in regressors:
        dd = d.copy()
        dd["_x"] = (dd[x] - dd[x].mean()) / dd[x].std()
        out[x] = {f"{h} t": round(fit(dd, y, "_x", c)["t"], 2)
                  for h, (y, c, _) in PRIMARY.items()}
    return pd.DataFrame(out).T


def main() -> None:
    cfg = load_config()
    out, figs = cfg.paths.processed, cfg.paths.figures
    sent = pd.read_parquet(out / "maec_sentences.parquet")
    idx = pd.read_parquet(out / "call_index.parquet")
    res = pd.read_parquet(out / "returns.parquet")
    calls = idx[idx["in_sample"]]

    feats_all = build_features(sent, calls, main_only=False)
    feats_main = build_features(sent, calls, main_only=True)
    feats_all.to_parquet(out / "voice_features_maec.parquet", index=False)
    feats_main.to_parquet(out / "voice_features_maec_main.parquet", index=False)

    d = prepare(res, feats_all)
    dm = prepare(res, feats_main)

    # ---------------- Primary (pre-registered)
    primary = primary_table(d)

    # ---------------- Exploratory
    dev_cols = [f"dev_{f}" for f in STRESS_FEATURES] + ["dev_speech_rate"]
    per_feature = tstat_grid(d, dev_cols)
    main_speaker = primary_table(dm)[["coef", "t", "p", "n"]]

    alt = {}
    for y in ["car_ff_2_5", "car_ff_2_20", "car_mkt_0_1", "car_mkt_2_60"]:
        r = fit(d, y, "vsi_z", "C(sue_decile) + beta_mkt")
        alt[y] = {"coef": f"{r['coef']:.4f}", "t": round(r["t"], 2), "p": round(r["p"], 4),
                  "n": r["n"]}
    alt = pd.DataFrame(alt).T

    sub = {}
    for name, mask in {
        "2015": d["call_date"].dt.year == 2015,
        "2016": d["call_date"].dt.year == 2016,
        "2017-18": d["call_date"].dt.year >= 2017,
        ">= 2 prior calls": d["n_prior"] >= 2,
    }.items():
        sub[name] = {f"{h} t": round(fit(d[mask], y, "vsi_z", c)["t"], 2)
                     for h, (y, c, _) in PRIMARY.items()}
        sub[name]["n"] = int(mask.sum())
    sub = pd.DataFrame(sub).T

    # ---------------- Figure: outcomes by VSI quintile (raw means, no controls)
    d["vsi_q"] = pd.qcut(d["vsi"], 5, labels=False) + 1
    g = d.groupby("vsi_q").agg(
        vol_ratio=("vol_post", "mean"), vol_pre=("vol_pre", "mean"),
        car01=("car_ff_0_1", "mean"), car260=("car_ff_2_60", "mean"),
    )
    g["vol_change"] = (g["vol_ratio"] / g["vol_pre"] - 1) * 100
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3))
    for ax, col, title in zip(
        axes, ["vol_change", "car01", "car260"],
        ["Volatility after vs. before (%)", "CAR days 0–1 (%)", "CAR days 2–60 (%)"],
        strict=True,
    ):
        vals = g[col] if col == "vol_change" else g[col] * 100
        ax.bar(g.index, vals, color="#2471a3")
        ax.axhline(0, color="black", lw=0.8)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Vocal Stress Index quintile\n(1 = calmer than usual, 5 = more stressed)",
                      fontsize=8)
    fig.tight_layout()
    fig.savefig(figs / "vsi_quintiles.png", dpi=150)
    plt.close(fig)

    n_calls = len(d)
    report = f"""# Week 3: voice vs. stock outcomes (MAEC, 2015–2018)

Generated by `scripts/week3_tests.py`. Hypotheses were committed before this ran:
[`docs/HYPOTHESES.md`](../docs/HYPOTHESES.md).

**Sample:** {n_calls:,} calls from {d['ticker'].nunique()} companies with at least one earlier
call (needed for "vs. normal"), voice features, and stock data. VSI is standardized, so each
coefficient is the effect of a one-standard-deviation increase in vocal stress.

## Primary tests (pre-registered)

{primary.to_markdown()}

Volatility is in log points (0.01 ≈ 1% higher volatility). CARs are in decimal returns
(0.001 = 0.1%). Standard errors are clustered by company, with quarter fixed effects.

![outcomes by VSI quintile](figures/vsi_quintiles.png)

## Exploratory (not used to claim a result)

### Each feature separately (t-statistics, deviation vs. company's earlier calls)

Signs here are raw (not stress-signed): e.g. a positive H1 t for `dev_mean_hnr` means
higher HNR goes with higher volatility.

{per_feature.to_markdown()}

### Main speaker only (calls with speaker labels)

{main_speaker.to_markdown()}

### Other return windows (VSI)

{alt.to_markdown()}

### Subsamples (VSI t-statistics)

{sub.to_markdown()}

## Notes

- Not yet controlled: text sentiment, size, value, momentum (week 6).
- Survivorship: companies that left Yahoo are missing (see week 2).
- About {(d['n_prior'] == 1).mean():.0%} of calls have only one earlier call, so their
  "normal" is a single call. That makes VSI noisy and biases effects toward zero.
"""
    (ROOT / "reports" / "week3_results.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
