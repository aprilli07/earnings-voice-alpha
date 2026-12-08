"""Collect recent earnings-call audio for a list of tickers (resumable).

    uv run python scripts/collect_recent.py NVDA                 # one company
    uv run python scripts/collect_recent.py --universe sp100     # tickers from universe file
    uv run python scripts/collect_recent.py NVDA --metadata-only # feeds + episode lists only
"""

from __future__ import annotations

import argparse
import json
import time

import pandas as pd
from tqdm import tqdm

from eva.config import ROOT, load_config
from eva.recent.castify import discover_feeds, download_episode, fetch_feed, free_gb


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("tickers", nargs="*")
    ap.add_argument("--universe", help="name of configs/universe_<name>.txt")
    ap.add_argument("--metadata-only", action="store_true")
    ap.add_argument("--since", default="2020-01-01", help="skip episodes published earlier")
    args = ap.parse_args()

    cfg = load_config()
    rc = cfg.recent
    base = cfg.paths.raw / rc.dir
    base.mkdir(parents=True, exist_ok=True)

    tickers = list(args.tickers)
    if args.universe:
        path = ROOT / "configs" / f"universe_{args.universe}.txt"
        tickers += [t.strip() for t in path.read_text().splitlines()
                    if t.strip() and not t.startswith("#")]
    tickers = sorted(set(tickers))

    # 1. Feeds (cached; only search for tickers we don't have yet)
    feeds_path = base / "feeds.csv"
    feeds = pd.read_csv(feeds_path) if feeds_path.exists() else pd.DataFrame(columns=["ticker"])
    searched_path = base / "searched.txt"  # tickers already looked up, found or not
    searched = set(searched_path.read_text().split()) if searched_path.exists() else set()
    todo = [t for t in tickers if t not in set(feeds["ticker"]) and t not in searched]
    for t in tqdm(todo, desc="discover"):
        found = discover_feeds([f"${t} earnings call podcast"])
        if len(found):
            feeds = pd.concat([feeds, found[found["ticker"] == t]]).drop_duplicates("ticker")
            feeds.to_csv(feeds_path, index=False)  # save progress after each ticker
        with open(searched_path, "a") as fh:
            fh.write(t + "\n")
    sel = feeds[feeds["ticker"].isin(tickers)]
    missing = sorted(set(tickers) - set(sel["ticker"]))
    print(f"feeds: {len(sel)} found, {len(missing)} missing {missing[:20]}")

    # 2. Episode lists (refetched each run so new calls appear)
    eps = []
    for f in tqdm(sel.itertuples(index=False), total=len(sel), desc="feeds"):
        try:
            eps.append(fetch_feed(f.feed_url, f.ticker))
        except Exception as e:  # noqa: BLE001
            print(f"  {f.ticker}: feed error {e}")
        time.sleep(0.5)
    episodes = pd.concat(eps, ignore_index=True)
    episodes = episodes[episodes["pub_date"] >= pd.Timestamp(args.since)].copy()
    # Some feeds post the same quarter twice; keep the later upload.
    episodes = (episodes.sort_values("pub_date")
                .drop_duplicates(["ticker", "fiscal_year", "fiscal_quarter"], keep="last"))
    episodes["audio_path"] = [
        str((base / "audio" / t / f"{d:%Y%m%d}_{eid}.opus").relative_to(ROOT))
        for t, d, eid in zip(episodes.ticker, episodes.pub_date, episodes.episode_id, strict=True)
    ]
    episodes["participants"] = episodes["participants"].map(json.dumps)

    meta_path = base / "episodes.parquet"
    if meta_path.exists():  # keep episodes from earlier runs for other tickers
        old = pd.read_parquet(meta_path)
        episodes = pd.concat([old[~old["ticker"].isin(sel["ticker"])], episodes])
    episodes.to_parquet(meta_path, index=False)
    print(f"episodes: {len(episodes)} total in metadata")
    if args.metadata_only:
        return

    # 3. Audio
    want = episodes[episodes["ticker"].isin(sel["ticker"])]
    done = failed = 0
    for e in tqdm(want.itertuples(index=False), total=len(want), desc="audio"):
        if free_gb(base) < rc.min_free_gb:
            print(f"stopping: less than {rc.min_free_gb} GB free")
            break
        try:
            if download_episode(e.audio_url, ROOT / e.audio_path, cfg.paths.interim / "tmp",
                                rc.opus_bitrate):
                done += 1
                time.sleep(rc.pause_seconds)
        except Exception as ex:  # noqa: BLE001
            failed += 1
            print(f"  {e.ticker} {e.title}: {ex}")
    print(f"audio: {done} downloaded, {failed} failed")


if __name__ == "__main__":
    main()
