from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest

from eva.config import load_config
from eva.ingest import maec
from eva.ingest.call_index import build_call_index


def test_maec_folder_name():
    assert maec.parse_folder_name("20150226_ADSK") == (datetime(2015, 2, 26), "ADSK")
    assert maec.parse_folder_name("20160101_BRK.B")[1] == "BRK.B"
    assert maec.parse_folder_name("README.md") is None


def test_maec_features_handle_undefined_and_spaces(tmp_path: Path):
    p = tmp_path / "features.csv"
    p.write_text(
        "Mean pitch,Jitter local,Audio Length\n143.6 ,--undefined--,1.5\n2.1E-3 ,3.7,0.4\n"
    )
    df = maec.read_features(p)
    assert list(df.columns) == ["mean_pitch", "jitter_local", "audio_length"]
    assert df.loc[0, "mean_pitch"] == pytest.approx(143.6)
    assert pd.isna(df.loc[0, "jitter_local"])
    assert df.loc[1, "mean_pitch"] == pytest.approx(0.0021)


def _call(call_id, ticker, date, source="maec", n=50, aligned=True, raw_audio=False):
    return {
        "call_id": call_id, "source": source, "ticker": ticker, "company": None,
        "call_date": pd.Timestamp(date), "n_sentences": n, "n_feature_rows": n,
        "text_audio_aligned": aligned, "audio_seconds": 100.0, "frac_pitch_missing": 0.0,
        "has_raw_audio": raw_audio, "has_speaker_labels": True, "n_speakers": 2,
        "main_speaker": None,
    }


def test_call_index_flags():
    cfg = load_config()
    calls = pd.DataFrame(
        [
            _call("a1", "AAA", "2016-02-01"),
            _call("a2", "AAA", "2016-05-02"),
            _call("a3", "AAA", "2016-08-01"),
            _call("short", "BBB", "2016-02-01", n=5),
            _call("weekend", "CCC", "2016-02-06"),  # a Saturday
            _call("misaligned", "DDD", "2016-02-01", aligned=False),
        ]
    )
    other = pd.DataFrame([_call("q1", "AAA", "2016-05-02", source="recent", raw_audio=True)])
    idx = build_call_index([calls, other], cfg).set_index("call_id")

    # Same ticker+date in both sources: keep the raw-audio copy.
    assert idx.loc["a2", "dup_of_other_source"] and not idx.loc["q1", "dup_of_other_source"]
    assert idx.loc["a3", "n_prior_calls"] == 3  # a1, a2, q1 come first
    assert idx.loc["weekend", "is_weekend"]
    assert not idx.loc[["short", "weekend", "misaligned", "a2"], "in_sample"].any()
    assert idx.loc[["a1", "a3", "q1"], "in_sample"].all()
