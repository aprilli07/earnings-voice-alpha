"""Per-call voice features and the Vocal Stress Index (see docs/HYPOTHESES.md)."""

from __future__ import annotations

import numpy as np
import pandas as pd

# Feature -> stress direction (+1: higher means more stress, -1: lower means more stress).
STRESS_FEATURES = {
    "mean_pitch": 1,
    "standard_deviation": 1,  # within-sentence pitch variability
    "jitter_local": 1,
    "shimmer_local": 1,
    "mean_hnr": -1,
    "degree_of_voice_breaks": 1,
}
EXTRA_FEATURES = ["speech_rate"]  # exploratory


def filter_sentences(s: pd.DataFrame, min_secs: float = 1.0,
                     pitch_range: tuple[float, float] = (60.0, 400.0)) -> pd.DataFrame:
    keep = (s["audio_length"] >= min_secs) & s["mean_pitch"].between(*pitch_range)
    return s[keep]


def main_speaker_sentences(s: pd.DataFrame) -> pd.DataFrame:
    """Sentences of the labeled speaker with the most audio in each call."""
    lab = s[s["speaker"].notna()]
    secs = lab.groupby(["call_id", "speaker"])["audio_length"].sum()
    main = secs.groupby(level=0).idxmax().map(lambda t: t[1]).rename("main")
    lab = lab.join(main, on="call_id")
    return lab[lab["speaker"] == lab["main"]].drop(columns="main")


def call_features(s: pd.DataFrame) -> pd.DataFrame:
    """One row per call: mean of each stress feature + speaking rate (words per second)."""
    g = s.groupby("call_id")
    out = g[list(STRESS_FEATURES)].mean()
    words = s["text"].str.split().str.len()
    out["speech_rate"] = words.groupby(s["call_id"]).sum() / g["audio_length"].sum()
    out["n_sentences_kept"] = g.size()
    return out.reset_index()


def vs_normal(feats: pd.DataFrame, calls: pd.DataFrame,
              features: list[str] | None = None) -> pd.DataFrame:
    """Deviation of each call from the mean of the company's *earlier* calls.

    Scaled by the feature's pooled within-company standard deviation, a fixed constant per
    feature, so features are comparable before averaging into the VSI.
    """
    features = features or list(STRESS_FEATURES) + EXTRA_FEATURES
    df = feats.merge(calls[["call_id", "ticker", "call_date"]], on="call_id")
    df = df.sort_values(["ticker", "call_date"]).reset_index(drop=True)
    g = df.groupby("ticker")
    df["n_prior"] = g.cumcount()
    multi = g["call_id"].transform("size") >= 2  # one-call firms have no within-firm spread
    for f in features:
        prior_mean = g[f].transform(lambda x: x.shift(1).expanding().mean())
        resid = (df[f] - g[f].transform("mean"))[multi]
        within_sd = pooled_within_sd(resid, df.loc[multi, "ticker"])
        df[f"dev_{f}"] = (df[f] - prior_mean) / within_sd
    return df


def pooled_within_sd(resid: pd.Series, groups: pd.Series) -> float:
    """sqrt(sum of squared within-group residuals / (N - number of groups))."""
    dof = resid.notna().sum() - groups[resid.notna()].nunique()
    return float(np.sqrt(resid.pow(2).sum() / dof))


def vocal_stress_index(df: pd.DataFrame) -> pd.Series:
    """Average of the six signed deviations; missing if any component is missing."""
    signed = pd.concat(
        [df[f"dev_{f}"] * sign for f, sign in STRESS_FEATURES.items()], axis=1
    )
    return signed.mean(axis=1, skipna=False)
