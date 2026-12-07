import numpy as np
import pandas as pd
import pytest

from eva.market.events import classify_timing, day0_position, match_calls_to_earnings
from eva.market.factors import parse_french_csv
from eva.market.returns import FACTORS, car, event_returns, sue

TS = pd.Timestamp


def test_parse_french_csv():
    text = (
        "This file was created by ...\n\n"
        ",Mkt-RF,SMB,HML,RMW,CMA,RF\n"
        "20150102,   -0.12,    0.20,   -0.30,    0.00,    0.10,    0.00\n"
        "20150105,    1.00,   -0.10,    0.05,    0.02,   -0.01,    0.01\n"
        "\nCopyright 2026 Eugene F. Fama and Kenneth R. French\n"
    )
    df = parse_french_csv(text)
    assert list(df.columns) == ["mkt_rf", "smb", "hml", "rmw", "cma", "rf"]
    assert len(df) == 2
    assert df.loc["2015-01-05", "mkt_rf"] == pytest.approx(0.01)  # percent -> decimal


@pytest.mark.parametrize(
    "ts, expected",
    [
        (TS("2016-02-25 06:00"), "bmo"),
        (TS("2016-02-25 09:29"), "bmo"),
        (TS("2016-02-25 12:00"), "dmh"),
        (TS("2016-02-25 16:00"), "amc"),
        (TS("2016-02-25 00:00"), "unknown"),
        (pd.NaT, "unknown"),
    ],
)
def test_classify_timing(ts, expected):
    assert classify_timing(ts) == expected


# Thu 2016-02-25, Fri 02-26, Mon 02-29, Tue 03-01
CAL = pd.DatetimeIndex(["2016-02-24", "2016-02-25", "2016-02-26", "2016-02-29", "2016-03-01"])


def test_day0_before_open_is_same_day():
    assert CAL[day0_position(CAL, TS("2016-02-25"), TS("2016-02-25 07:00"), "bmo")] == TS(
        "2016-02-25"
    )


def test_day0_after_close_is_next_day():
    assert CAL[day0_position(CAL, TS("2016-02-25"), TS("2016-02-25 16:05"), "amc")] == TS(
        "2016-02-26"
    )


def test_day0_friday_after_close_rolls_to_monday():
    assert CAL[day0_position(CAL, TS("2016-02-26"), TS("2016-02-26 16:05"), "amc")] == TS(
        "2016-02-29"
    )


def test_day0_unknown_timing_is_conservative():
    assert CAL[day0_position(CAL, TS("2016-02-25"), pd.NaT, "unknown")] == TS("2016-02-26")


def test_day0_never_before_the_call():
    # Release before the open on Thursday, but the call happened Friday.
    assert CAL[day0_position(CAL, TS("2016-02-26"), TS("2016-02-25 07:00"), "bmo")] == TS(
        "2016-02-26"
    )


def test_match_calls_to_earnings_picks_closest_within_window():
    calls = pd.DataFrame(
        {"call_id": ["a", "b"], "ticker": ["AAA", "AAA"],
         "call_date": [TS("2016-02-25"), TS("2016-06-01")]}
    )
    earnings = pd.DataFrame(
        {"ticker": ["AAA"] * 3,
         "earnings_ts": [TS("2016-02-24 16:00"), TS("2016-02-27 07:00"), TS("2016-05-10 16:00")],
         "eps_estimate": [0.1, 0.2, 0.3], "eps_actual": [0.1, 0.2, 0.3]}
    )
    out = match_calls_to_earnings(calls, earnings, max_days=3).set_index("call_id")
    assert out.loc["a", "earnings_ts"] == TS("2016-02-24 16:00")
    assert out.loc["a", "timing"] == "amc"
    assert pd.isna(out.loc["b", "earnings_ts"])  # 22 days away: no match
    assert out.loc["b", "timing"] == "unknown"


def test_car_requires_complete_window():
    ar = np.array([0.01, 0.02, np.nan, 0.03])
    assert car(ar, 0, (0, 1)) == pytest.approx(0.03)
    assert np.isnan(car(ar, 0, (0, 2)))
    assert np.isnan(car(ar, 3, (0, 1)))  # runs past the end


def test_event_returns_recovers_beta_and_abnormal_return():
    rng = np.random.default_rng(0)
    n, pos = 400, 300
    f = pd.DataFrame(rng.normal(0, 0.01, (n, len(FACTORS))), columns=FACTORS)
    f["rf"] = 0.0001
    r = f["rf"].to_numpy() + 1.2 * f["mkt_rf"].to_numpy() + rng.normal(0, 0.001, n)
    r[pos : pos + 2] += 0.05  # a 5% abnormal jump on days 0 and 1
    stats, path = event_returns(r, f, pos, [(0, 1), (2, 20)], (-250, -30), 120)
    assert stats["beta_mkt"] == pytest.approx(1.2, abs=0.05)
    assert stats["car_ff_0_1"] == pytest.approx(0.10, abs=0.01)
    assert abs(stats["car_ff_2_20"]) < 0.02
    assert stats["n_est_obs"] == 221
    assert path.loc[path.day == 0, "ar_ff"].iloc[0] == pytest.approx(0.05, abs=0.005)


def test_event_returns_needs_enough_history():
    f = pd.DataFrame(np.zeros((100, len(FACTORS))), columns=FACTORS)
    f["rf"] = 0.0
    stats, _ = event_returns(np.zeros(100), f, 80, [(0, 1)], (-250, -30), 120)
    assert np.isnan(stats["car_ff_0_1"]) and stats["car_mkt_0_1"] == 0.0


def test_sue():
    assert sue(1.10, 1.00, 50.0) == pytest.approx(0.002)
    assert np.isnan(sue(1.10, np.nan, 50.0))
    assert np.isnan(sue(1.10, 1.00, 0.0))
