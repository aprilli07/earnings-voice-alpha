"""Parse the MAEC dataset (Li et al., CIKM 2020).

Layout (after cloning the repo into data/raw/maec):
    MAEC_Dataset/<YYYYMMDD>_<TICKER>/text.txt        one sentence per line
    MAEC_Dataset/<YYYYMMDD>_<TICKER>/features.csv    one row of Praat features per sentence
    MAEC_Dataset_Person_Label/<same>/text.csv        Person,Sentence (anonymous speaker ids)
"""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

import pandas as pd
from tqdm import tqdm

FOLDER_RE = re.compile(r"^(\d{8})_([A-Z0-9.\-]+)$")


def snake(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")


def parse_folder_name(name: str) -> tuple[datetime, str] | None:
    m = FOLDER_RE.match(name)
    if not m:
        return None
    return datetime.strptime(m.group(1), "%Y%m%d"), m.group(2)


def read_features(path: Path) -> pd.DataFrame:
    """Praat features: values carry trailing spaces and '--undefined--' for missing."""
    df = pd.read_csv(path, dtype=str)
    df.columns = [snake(c) for c in df.columns]
    return df.apply(lambda s: pd.to_numeric(s.str.strip(), errors="coerce"))


def read_text(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(errors="replace").splitlines()]


def read_person_labels(path: Path) -> pd.Series | None:
    if not path.exists():
        return None
    return pd.read_csv(path)["Person"]


def load_maec(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (calls, sentences).

    calls: one row per call with alignment and quality diagnostics.
    sentences: one row per sentence with text, speaker id and voice features.
    """
    data_dir = root / "MAEC_Dataset"
    label_dir = root / "MAEC_Dataset_Person_Label"
    calls, sentences = [], []

    for folder in tqdm(sorted(data_dir.iterdir()), desc="MAEC"):
        parsed = parse_folder_name(folder.name)
        if not folder.is_dir() or parsed is None:
            continue
        call_date, ticker = parsed
        text = read_text(folder / "text.txt")
        feats = read_features(folder / "features.csv")
        persons = read_person_labels(label_dir / folder.name / "text.csv")

        aligned = len(text) == len(feats)
        persons_aligned = persons is not None and len(persons) == len(text)
        call_id = f"maec_{folder.name}"

        calls.append(
            {
                "call_id": call_id,
                "source": "maec",
                "ticker": ticker,
                "company": None,
                "call_date": call_date,
                "n_sentences": len(text),
                "n_feature_rows": len(feats),
                "text_audio_aligned": aligned,
                "audio_seconds": feats["audio_length"].sum(),
                "frac_pitch_missing": feats["mean_pitch"].isna().mean() if len(feats) else 1.0,
                "has_raw_audio": False,
                "has_speaker_labels": persons_aligned,
                "n_speakers": persons.nunique() if persons_aligned else None,
                "main_speaker": None,
            }
        )

        if aligned:
            sent = feats.copy()
            sent.insert(0, "text", text)
            sent.insert(0, "sent_idx", range(len(text)))
            sent.insert(0, "call_id", call_id)
            sent["speaker"] = persons.values if persons_aligned else None
            sentences.append(sent)

    return pd.DataFrame(calls), pd.concat(sentences, ignore_index=True)
