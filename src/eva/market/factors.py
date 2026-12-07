"""Fama-French 5 factors + momentum (daily) from the Ken French data library."""

from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path

import pandas as pd
import requests

BASE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
FILES = {
    "ff5": "F-F_Research_Data_5_Factors_2x3_daily_CSV.zip",
    "mom": "F-F_Momentum_Factor_daily_CSV.zip",
}
DATE_ROW = re.compile(r"^\s*\d{8}\s*,")


def download_factors(dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    for name in FILES.values():
        path = dest / name
        if not path.exists():
            r = requests.get(BASE + name, timeout=60)
            r.raise_for_status()
            path.write_bytes(r.content)


def parse_french_csv(text: str) -> pd.DataFrame:
    """French CSVs have a free-text preamble, a header row starting with ',',
    then YYYYMMDD rows in percent, then a copyright footer."""
    lines = text.splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.startswith(","))
    header = ["date"] + [h.strip() for h in lines[start].split(",")[1:]]
    rows = []
    for ln in lines[start + 1 :]:
        if not DATE_ROW.match(ln):
            break
        rows.append([x.strip() for x in ln.split(",")])
    df = pd.DataFrame(rows, columns=header)
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d")
    df = df.set_index("date").astype(float) / 100.0
    df.columns = [c.lower().replace("-", "_") for c in df.columns]
    return df


def _read_zip(path: Path) -> str:
    with zipfile.ZipFile(path) as z:
        return io.TextIOWrapper(z.open(z.namelist()[0]), errors="replace").read()


def load_factors(dest: Path) -> pd.DataFrame:
    """Daily decimal returns: mkt_rf, smb, hml, rmw, cma, rf, mom."""
    ff5 = parse_french_csv(_read_zip(dest / FILES["ff5"]))
    mom = parse_french_csv(_read_zip(dest / FILES["mom"]))
    mom.columns = ["mom"]
    return ff5.join(mom, how="inner")
