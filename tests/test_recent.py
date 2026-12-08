import pandas as pd

from eva.recent.castify import parse_duration, parse_feed, parse_participants

FEED = """<?xml version="1.0" encoding="UTF-8"?>
<rss xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd" version="2.0">
<channel>
  <title>NVIDIA Corp Earnings Call Podcast ($NVDA)</title>
  <item>
    <title>NVIDIA Corp ($NVDA) Q3 2027 Earnings Call</title>
    <pubDate>Tue, 17 Nov 2026 00:00:00 +0000</pubDate>
    <itunes:duration>0</itunes:duration>
    <enclosure url="https://casti.fyi/audio/abc/7bae1f7d.mp3" type="audio/mpeg" length="0"/>
    <description>Listen to the call.

Participants:
Toshiya Hari - VP of Investor Relations
Colette Kress - Interim CEO, EVP, and CFO
C.J. Muse - Senior Managing Director, Cantor Fitzgerald

Chapters:
00:00 Intro</description>
  </item>
  <item>
    <title>NVIDIA Corp ($NVDA) Q1 2024 Earnings Call</title>
    <pubDate>Wed, 24 May 2023 17:00:00 +0000</pubDate>
    <itunes:duration>1:08:16</itunes:duration>
    <enclosure url="https://casti.fyi/audio/abc/9f00aa11" type="audio/mpeg" length="123"/>
    <description>NVDA - Earnings call Q1 2024</description>
  </item>
</channel>
</rss>"""


def test_parse_duration():
    assert parse_duration("1:08:16") == 4096
    assert parse_duration("54:54") == 3294
    assert parse_duration("0") is None
    assert parse_duration(None) is None


def test_parse_participants():
    desc = FEED.split("<description>")[1].split("</description>")[0]
    p = parse_participants(desc)
    assert [x["name"] for x in p] == ["Toshiya Hari", "Colette Kress", "C.J. Muse"]
    assert p[1]["role"] == "Interim CEO, EVP, and CFO"
    assert parse_participants("NVDA - Earnings call Q1 2024") == []


def test_parse_feed():
    eps = parse_feed(FEED, "NVDA")
    assert len(eps) == 2
    first = eps.iloc[0]
    assert (first.fiscal_quarter, first.fiscal_year) == (3, 2027)
    assert first.pub_date == pd.Timestamp("2026-11-17")
    assert first.episode_id == "7bae1f7d"  # extension stripped
    assert pd.isna(first.duration_s)
    assert eps.iloc[1].episode_id == "9f00aa11"
    assert eps.iloc[1].duration_s == 4096
    assert eps.iloc[1].participants == []
