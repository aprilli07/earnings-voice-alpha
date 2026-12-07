"""Build data/processed/call_index.parquet and maec_sentences.parquet."""

from eva.config import load_config
from eva.ingest.call_index import build_call_index
from eva.ingest.maec import load_maec


def main() -> None:
    cfg = load_config()
    raw, out = cfg.paths.raw, cfg.paths.processed
    out.mkdir(parents=True, exist_ok=True)

    maec_calls, maec_sentences = load_maec(raw / cfg.sources["maec"].dir)

    idx = build_call_index([maec_calls], cfg)
    idx.to_parquet(out / "call_index.parquet", index=False)
    maec_sentences.to_parquet(out / "maec_sentences.parquet", index=False)

    print(f"call_index: {len(idx)} calls, {int(idx['in_sample'].sum())} in sample")
    print(f"maec_sentences: {len(maec_sentences):,} sentences")


if __name__ == "__main__":
    main()
