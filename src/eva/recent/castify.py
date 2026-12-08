"""Collect recent earnings-call audio from Castify podcast feeds.

Castify is an unofficial rebroadcaster (not affiliated with the companies). The audio is
used for private research only: it is stored under data/raw (gitignored) and never
redistributed. Only derived features and results are published.

Feeds are found through the public Apple Podcasts search API. Each feed item lists the call
participants with their roles, which identifies the CEO and CFO.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import time
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime
from pathlib import Path

import pandas as pd
import requests

ITUNES_SEARCH = "https://itunes.apple.com/search"
HEADERS = {"User-Agent": "earnings-voice-research/0.1 (private academic project)"}
NS = {"itunes": "http://www.itunes.com/dtds/podcast-1.0.dtd"}
TICKER_RE = re.compile(r"\(\$([A-Z][A-Z0-9.\-]*)\)")
QUARTER_RE = re.compile(r"\bQ([1-4])\s+(\d{4})\b")
PARTICIPANT_RE = re.compile(r"^\s*([^\n\-][^\n]*?)\s+-\s+(.+?)\s*$")


# ----------------------------------------------------------------------------- discovery
def _search(term: str, retries: int = 4) -> requests.Response:
    """Apple's search API rate-limits (HTTP 429); back off and retry."""
    for attempt in range(retries):
        r = requests.get(
            ITUNES_SEARCH,
            params={"term": term, "media": "podcast", "entity": "podcast", "limit": 200},
            headers=HEADERS, timeout=30,
        )
        if r.status_code != 429:
            r.raise_for_status()
            return r
        time.sleep(60 * (attempt + 1))
    r.raise_for_status()
    return r


def discover_feeds(terms: list[str], pause: float = 3.0) -> pd.DataFrame:
    """Search Apple Podcasts for Castify earnings-call feeds; one row per ticker."""
    rows = {}
    for term in terms:
        r = _search(term)
        for res in r.json().get("results", []):
            feed = res.get("feedUrl", "")
            m = TICKER_RE.search(res.get("collectionName", ""))
            if "casti.fyi" in feed and m:
                rows[m.group(1)] = {
                    "ticker": m.group(1),
                    "show": res["collectionName"],
                    "feed_url": feed,
                    "n_episodes": res.get("trackCount"),
                }
        time.sleep(pause)
    cols = ["ticker", "show", "feed_url", "n_episodes"]
    return pd.DataFrame(list(rows.values()), columns=cols).sort_values("ticker").reset_index(
        drop=True
    )


# ----------------------------------------------------------------------------- feeds
def parse_participants(description: str) -> list[dict]:
    """Lines between 'Participants:' and the next blank line, formatted 'Name - Role'."""
    if "Participants:" not in description:
        return []
    block = description.split("Participants:", 1)[1].strip().split("\n\n", 1)[0]
    out = []
    for line in block.splitlines():
        m = PARTICIPANT_RE.match(line)
        if m:
            out.append({"name": m.group(1).strip(), "role": m.group(2).strip()})
    return out


def parse_duration(text: str | None) -> float | None:
    if not text or text == "0":
        return None
    parts = [float(p) for p in text.split(":")]
    secs = 0.0
    for p in parts:
        secs = secs * 60 + p
    return secs


def parse_feed(xml_text: str, ticker: str) -> pd.DataFrame:
    root = ET.fromstring(xml_text)
    rows = []
    for item in root.findall("./channel/item"):
        enc = item.find("enclosure")
        if enc is None or not enc.get("url"):
            continue
        title = item.findtext("title") or ""
        desc = item.findtext("description") or ""
        q = QUARTER_RE.search(title)
        rows.append(
            {
                "ticker": ticker,
                "title": title,
                "fiscal_quarter": int(q.group(1)) if q else None,
                "fiscal_year": int(q.group(2)) if q else None,
                "pub_date": parsedate_to_datetime(item.findtext("pubDate")).replace(tzinfo=None),
                "duration_s": parse_duration(item.findtext("itunes:duration", namespaces=NS)),
                "audio_url": enc.get("url"),
                "episode_id": Path(enc.get("url").rstrip("/").split("/")[-1]).stem,
                "participants": parse_participants(desc),
            }
        )
    return pd.DataFrame(rows)


def fetch_feed(feed_url: str, ticker: str) -> pd.DataFrame:
    r = requests.get(feed_url, headers=HEADERS, timeout=60)
    r.raise_for_status()
    return parse_feed(r.text, ticker)


# ----------------------------------------------------------------------------- audio
def free_gb(path: Path) -> float:
    return shutil.disk_usage(path).free / 1e9


def download_episode(url: str, dest: Path, tmp_dir: Path, bitrate: str) -> bool:
    """Stream the mp3 to a temp file, convert to 16 kHz mono Opus, delete the mp3."""
    if dest.exists():
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp = tmp_dir / (dest.stem + ".mp3")
    try:
        with requests.get(url, headers=HEADERS, stream=True, timeout=120) as r:
            r.raise_for_status()
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
        part = dest.with_suffix(".part.opus")
        subprocess.run(
            ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(tmp),
             "-ac", "1", "-ar", "16000", "-c:a", "libopus", "-b:a", bitrate,
             "-application", "voip", str(part)],
            check=True,
        )
        part.rename(dest)  # only a complete file gets the final name
        return True
    finally:
        tmp.unlink(missing_ok=True)


def probe_audio(path: Path) -> dict:
    """Duration and source bitrate info via ffprobe."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration,bit_rate",
         "-of", "default=noprint_wrappers=1", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout
    info = dict(line.split("=", 1) for line in out.strip().splitlines())
    return {"duration_s": float(info.get("duration", "nan"))}
