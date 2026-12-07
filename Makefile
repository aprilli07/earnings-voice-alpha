.PHONY: data index audit market returns week3 test lint all

RAW := data/raw
MAEC_REPO := https://github.com/Earnings-Call-Dataset/MAEC-A-Multimodal-Aligned-Earnings-Conference-Call-Dataset-for-Financial-Risk-Prediction.git

data:
	@test -d $(RAW)/maec || git clone --depth 1 $(MAEC_REPO) $(RAW)/maec

index:
	uv run python scripts/build_index.py

audit:
	uv run python scripts/data_audit.py

market:
	uv run python scripts/download_market.py

returns:
	uv run python scripts/build_returns.py
	uv run python scripts/pead_check.py

week3:
	uv run python scripts/week3_tests.py
	uv run python scripts/measurement_checks.py

test:
	uv run pytest -q

lint:
	uv run ruff check src scripts tests

all: data index audit market returns week3 test
