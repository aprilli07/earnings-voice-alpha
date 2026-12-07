"""Combine sources into one call index with sample filters and quality flags."""

from __future__ import annotations

import pandas as pd

from eva.config import Config

COLUMNS = [
    "call_id", "source", "ticker", "company", "call_date",
    "n_sentences", "n_feature_rows", "text_audio_aligned", "audio_seconds",
    "frac_pitch_missing", "has_raw_audio", "has_speaker_labels", "n_speakers", "main_speaker",
]


def build_call_index(frames: list[pd.DataFrame], cfg: Config) -> pd.DataFrame:
    idx = pd.concat([f[COLUMNS] for f in frames if len(f)], ignore_index=True)
    idx["call_date"] = pd.to_datetime(idx["call_date"])
    idx = idx.sort_values(["ticker", "call_date", "source"], na_position="last")

    # Calls are on trading days; a weekend date means the folder date is wrong.
    idx["is_weekend"] = idx["call_date"].dt.day_of_week >= 5

    # The same call can appear in two sources. Prefer the copy with raw audio.
    idx["dup_of_other_source"] = (
        idx["ticker"].notna()
        & idx.duplicated(["ticker", "call_date"], keep=False)
        & ~idx["has_raw_audio"]
    )

    # Executive-relative features need earlier calls from the same company.
    idx["n_prior_calls"] = idx.groupby("ticker", dropna=False).cumcount()
    idx.loc[idx["ticker"].isna(), "n_prior_calls"] = pd.NA

    # Call time (before open / after close) is not in either dataset. Week 2 assumes
    # the worst case (after close), so the drift window starts on day +2 regardless.
    idx["call_time"] = "unknown"

    s = cfg.sample
    idx["in_sample"] = (
        idx["text_audio_aligned"]
        & (idx["n_sentences"] >= s.min_sentences)
        & idx["call_date"].between(pd.Timestamp(s.start_date), pd.Timestamp(s.end_date))
        & ~idx["is_weekend"]
        & ~idx["dup_of_other_source"]
    )
    return idx.reset_index(drop=True)
