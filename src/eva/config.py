"""Load and validate configs/config.yaml."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import yaml
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[2]


class Paths(BaseModel):
    raw: Path
    interim: Path
    processed: Path
    figures: Path

    def resolved(self) -> Paths:
        return Paths(**{k: ROOT / v for k, v in self.model_dump().items()})


class Source(BaseModel):
    repo: str
    dir: str


class Sample(BaseModel):
    min_sentences: int
    start_date: date
    end_date: date


class Market(BaseModel):
    price_start: date
    price_end: date
    estimation_window: tuple[int, int]
    min_estimation_obs: int
    match_max_days: int
    sue_price_lag: int


class Recent(BaseModel):
    dir: str
    min_free_gb: float
    pause_seconds: float
    opus_bitrate: str


class Config(BaseModel):
    paths: Paths
    sources: dict[str, Source]
    sample: Sample
    event_windows: list[tuple[int, int]]
    market: Market
    recent: Recent


def load_config(path: Path | None = None) -> Config:
    path = path or ROOT / "configs" / "config.yaml"
    cfg = Config(**yaml.safe_load(path.read_text()))
    cfg.paths = cfg.paths.resolved()
    return cfg
