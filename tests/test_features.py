import numpy as np
import pandas as pd
import pytest

from eva.features.voice import (
    STRESS_FEATURES,
    call_features,
    filter_sentences,
    main_speaker_sentences,
    pooled_within_sd,
    vocal_stress_index,
    vs_normal,
)


def _sentences():
    return pd.DataFrame(
        {
            "call_id": ["c1"] * 4,
            "speaker": ["P0", "P0", "P1", "P1"],
            "text": ["one two three", "four five", "six", "seven eight"],
            "audio_length": [1.5, 1.0, 3.0, 0.5],
            "mean_pitch": [120.0, 130.0, 200.0, 500.0],
            **{f: [1.0, 1.0, 1.0, 1.0] for f in STRESS_FEATURES if f != "mean_pitch"},
        }
    )


def test_filter_sentences_drops_short_and_bad_pitch():
    kept = filter_sentences(_sentences())
    assert list(kept["text"]) == ["one two three", "four five", "six"]


def test_main_speaker_is_most_audio():
    s = _sentences()
    main = main_speaker_sentences(s)
    assert set(main["speaker"]) == {"P1"}  # 3.5s vs. 2.5s


def test_call_features_speech_rate():
    f = call_features(filter_sentences(_sentences())).set_index("call_id")
    assert f.loc["c1", "speech_rate"] == pytest.approx(6 / 5.5)  # 6 words / 5.5 s
    assert f.loc["c1", "mean_pitch"] == pytest.approx(150.0)


def _feats(values: dict[str, list[float]]):
    calls = pd.DataFrame(
        {
            "call_id": ["a1", "a2", "a3", "b1", "b2"],
            "ticker": ["A", "A", "A", "B", "B"],
            "call_date": pd.to_datetime(
                ["2016-01-10", "2016-04-10", "2016-07-10", "2016-01-10", "2016-04-10"]
            ),
        }
    )
    feats = pd.DataFrame({"call_id": calls["call_id"], **values})
    return feats, calls


def test_vs_normal_uses_only_earlier_calls():
    feats, calls = _feats({"mean_pitch": [1.0, 3.0, 5.0, 10.0, 12.0]})
    out = vs_normal(feats, calls, ["mean_pitch"]).set_index("call_id")
    assert np.isnan(out.loc["a1", "dev_mean_pitch"])  # no history
    assert out.loc["a3", "n_prior"] == 2

    # Changing a *later* call must not change an earlier call's (unscaled) deviation.
    # The scale is one fixed constant per feature, so compare dev * scale.
    def unscaled(f):
        out = vs_normal(f, calls, ["mean_pitch"]).set_index("call_id")
        merged = f.merge(calls, on="call_id")
        resid = merged["mean_pitch"] - merged.groupby("ticker")["mean_pitch"].transform("mean")
        sd = pooled_within_sd(resid, merged["ticker"])
        return out["dev_mean_pitch"] * sd

    feats2 = feats.copy()
    feats2.loc[feats2.call_id == "a3", "mean_pitch"] = 100.0
    assert unscaled(feats)["a2"] == pytest.approx(2.0)  # 3 - mean(1)
    assert unscaled(feats2)["a2"] == pytest.approx(2.0)  # unchanged by the later call


def test_vs_normal_deviation_value():
    feats, calls = _feats({"mean_pitch": [1.0, 3.0, 5.0, 10.0, 12.0]})
    out = vs_normal(feats, calls, ["mean_pitch"]).set_index("call_id")
    # pooled within-firm sd: A resid (-2,0,2), B resid (-1,1) -> SS=10, dof=5-2=3
    sd = np.sqrt(10 / 3)
    assert out.loc["a3", "dev_mean_pitch"] == pytest.approx((5.0 - 2.0) / sd)
    assert out.loc["b2", "dev_mean_pitch"] == pytest.approx((12.0 - 10.0) / sd)


def test_vsi_flips_hnr_and_needs_all_components():
    row = {f"dev_{f}": 1.0 for f in STRESS_FEATURES}
    df = pd.DataFrame([row, {**row, "dev_mean_hnr": np.nan}])
    vsi = vocal_stress_index(df)
    # five components at +1 and HNR at +1 flipped to -1 -> (5 - 1) / 6
    assert vsi.iloc[0] == pytest.approx(4 / 6)
    assert np.isnan(vsi.iloc[1])
