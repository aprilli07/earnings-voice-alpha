# Earnings Voice Alpha

**Do executives' voices on earnings calls predict where their stock goes next?**

When a CEO sounds more stressed than usual on an earnings call (shakier voice, more pauses,
unusual pitch), does the stock do worse afterward, even after accounting for the actual
results and what they said?

> **Status:** Week 3 of 8 complete (first voice-vs-stock tests: no effect found on 2015–2018 data). Results will be added here as they come in.

---

## Contents

1. [Approach](#approach)
2. [Data](#data)
3. [Plan](#plan)
4. [Repository layout](#repository-layout)
5. [Setup](#setup)
6. [Tech stack](#tech-stack)
7. [Methodology notes](#methodology-notes)
8. [Risks and mitigations](#risks-and-mitigations)
9. [References](#references)

---

## Approach

```
Earnings-call audio
   → voice measurements per sentence (pitch, jitter, shimmer, loudness, pauses…)
   → summarize per call, per speaker, per section (prepared remarks vs. Q&A)
   → compare with the same executive's previous calls ("vs. their normal")
   → match with the stock's abnormal return after the call
   → test: does unusual voice predict returns beyond earnings surprise and text sentiment?
```

The key idea is **executive-relative features**. Raw pitch mostly tells you *who* is talking.
How far a CEO's voice moves from *their own usual voice* is a much cleaner stress signal.

---

## Data

| Layer | Source | Years | Calls | Raw audio? | Role |
|---|---|---|---|---|---|
| **1. Historical** | [MAEC](https://github.com/Earnings-Call-Dataset/) (Li et al., CIKM 2020) | 2015–2018 | 3,194 usable | No: 29 Praat voice features per sentence | Main test on a large sample |
| **2. Recent** | Castify podcast feeds (unofficial rebroadcasts; private research use, never redistributed) | 2025–2026 (8 large caps from 2020) | 817 calls, 83 of the S&P 100 | Yes | Independent retest with known speakers and raw audio |
| **3. Showcase** | Jensen Huang's Senate Banking testimony (Dec 3, 2026) + NVIDIA earnings calls | 2023–2026 | 1 + ~12 | Yes | Demo chart: one CEO's voice under pressure vs. his normal |

Plus, all free:
- Daily stock prices: `yfinance`
- Risk factors: [Ken French data library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html)
  (Fama-French 5 factors + momentum)
- Earnings estimates and actuals, for earnings surprise

Data is **never committed** to this repo.

### Week 1 audit summary

Full report: [`reports/data_audit.md`](reports/data_audit.md)

| | |
|---|---|
| Usable calls | 3,194 (of 3,443) |
| Companies | 1,178 |
| Sentences with voice features | 394,277 |
| Missing voice values | under 4% per feature |
| Calls with speaker labels | 68% |
| Calls with ≥ 2 earlier calls from the same company | 1,254 (thin history: fixed by recent data) |
| Gaps | December 2016 has no calls |

### Week 2 returns summary

Full report: [`reports/week2_returns.md`](reports/week2_returns.md)

| | |
|---|---|
| Calls with price data | 2,269 of 3,194 (355 of 1,178 companies are gone from Yahoo: delisted, acquired or renamed) |
| Calls with earnings surprise (SUE) | 2,190 |
| Calls with 60-day abnormal returns | 2,263 |
| Release timing from Yahoo timestamps | 1,301 before open, 1,076 after close, 18 during hours, 799 unknown |
| Immediate reaction, top vs. bottom surprise decile (days 0–1) | **+10.5%** (t = 11.5) |
| Drift, top vs. bottom decile (days 2–60) | +0.4% (t = 0.3, not significant) |

![cumulative returns by surprise decile](reports/figures/pead_paths.png)

**Takeaways:**
1. **The pipeline is correct.** Returns jump exactly on day 0 and scale with the size of the
   earnings surprise.
2. **Classic post-earnings drift is gone in this sample.** Prices absorb the news within a day
   or two, consistent with research showing drift has largely disappeared for larger stocks
   since the 2000s.
3. **What it means for the voice test:** the bar is high, because the market prices the
   *content* of earnings news quickly. Voice must carry information that numbers and words
   don't. A positive result also can't just be drift in disguise. Week 3 therefore tests
   three outcomes: the day 0–1 reaction beyond what SUE explains, days 2–60 drift, and
   post-call volatility.
4. **Survivorship:** the sample tilts toward companies that still exist today. This is a
   stated limitation; fixing it needs paid data (CRSP).

### Week 3 results: voice vs. stock outcomes

Hypotheses were committed before testing: [`docs/HYPOTHESES.md`](docs/HYPOTHESES.md).
Full report: [`reports/week3_results.md`](reports/week3_results.md)

**Sample:** 1,395 calls from 589 companies (needs an earlier call for "vs. normal", stock
data and an earnings surprise).

| Pre-registered test | Effect of +1 SD vocal stress | t | p | Result |
|---|---|---|---|---|
| H1: post-call volatility | −0.3% | −0.28 | 0.78 | No effect |
| H2: immediate reaction (days 0–1) | +0.14% | 0.63 | 0.53 | No effect |
| H3: drift (days 2–60) | +0.06% | 0.16 | 0.87 | No effect |

**Takeaways:**
1. **No evidence that vocal stress predicts returns or volatility in 2015–2018 MAEC data.**
   None of the three pre-registered tests is close to significant, and none has the predicted
   sign.
2. **The exploratory checks agree.** No single voice feature reaches |t| > 1.5 for any outcome.
   One main-speaker-only result (volatility, t = −2.1) has the *opposite* sign to the
   prediction and would not survive a correction for the ~40 exploratory tests run.
3. **Why this may be a weak test rather than a final answer:** 42% of calls have only one
   earlier call as their "normal"; speaker IDs can't be linked across calls, so changes in
   who answers add noise; MAEC's features come from automatic alignment of low-quality audio.
   All of these push effects toward zero.
4. **The measurement itself works** ([`reports/measurement_checks.md`](reports/measurement_checks.md)):
   who is speaking explains 6–19× more of the sentence-to-sentence voice variation than
   shuffled labels, and a company's voice features correlate 0.44–0.66 with its previous call
   (vs. ~0 for a random call). Executives do not sound measurably more stressed when they miss
   estimates (+0.05 SD, t = 0.76), so the stress *interpretation* is unconfirmed.
5. **Next:** the recent 2023–2026 calls (weeks 4–5) fix the main weaknesses: 8–12 calls per
   company, identified speakers (CEO vs. CFO), and raw audio for better features. They are an
   independent second test of the same hypotheses.

---

## Plan

Eight weeks at about 8–12 hours per week.

### ✅ Week 1: Repo setup and data audit
- Project structure, Python 3.11 environment with `uv`, `Makefile`, tests, linting
- Load MAEC: parse transcripts, voice features and speaker labels for every call
- Build the **call index**: one row per call with quality flags (alignment, length, weekend
  dates, duplicates, company history) and an `in_sample` flag
- Data audit report with charts
- **Output:** `call_index.parquet`, `maec_sentences.parquet`, `reports/data_audit.md`

### ✅ Week 2: Stock data and returns
- Daily prices for all MAEC companies plus a market benchmark
- Fama-French 5 factors + momentum
- **Abnormal returns** over trading-day windows [0,1], [2,5], [2,20], [2,60] after each call:
  market-adjusted and factor-adjusted (betas estimated on days −250 to −30)
- **Earnings surprise** (SUE): actual vs. expected EPS
- **Sanity check:** reproduce post-earnings announcement drift (good-surprise stocks keep
  rising). If it doesn't show up, there's a bug.
- **Survivorship report:** how many companies are missing because they were later delisted
- **Output:** `returns.parquet`, drift chart

### ✅ Week 3: First results on MAEC
- Identify the main executive per call (most-spoken labeled speaker)
- Summarize voice features per call: means, variability, share of extreme values
- Build **executive-relative features**: z-scores vs. the company's previous calls
- First look: correlations and simple regressions of voice features on abnormal returns
- **Output:** `voice_features_maec.parquet`, first results table

### Week 4: Collect recent calls (done)
- **Source decision:** paid audio APIs cost $74–129/month and official free sources keep no
  back catalog (Apple deletes replays after 2 weeks; NVIDIA keeps one quarter). Castify's free
  podcast feeds were the only free source with history. They are unofficial rebroadcasts, so
  the audio is kept private (gitignored) and only derived features and results are published.
- Universe: current S&P 100. Found 83 companies, 817 calls: 8 large caps with ~29 calls
  (2020–2026), 75 companies with 7–8 calls (2025–2026); 17 companies not on Castify.
- Only 140 of 817 episodes (mostly late 2026) list participants with roles; the rest will
  need speakers identified from the operator's introductions in the transcript.
- Audio converted to 16 kHz mono Opus (~11 MB/hour): 8.0 GB total, 12.6 hours to download.
  Resumable collector with a disk-space guard; 3 transient server errors succeeded on retry.
- **Result:** all 817 calls downloaded. Median length 60 min (feed durations match the files
  to within 1 s). Flagged for week 5 checks: COST Q3 2025 (5 min, likely truncated), VZ Q1 2025
  (19 min), TMUS Q4 2025 (132 min, unusually long).
- **Output:** `data/raw/recent/episodes.parquet` + audio

### Week 5: Process recent audio
- Transcribe with `mlx-whisper` (local, free)
- Speaker diarization with `pyannote`; map speakers to CEO / CFO / analyst roles
- Split **prepared remarks vs. Q&A** (unscripted answers are where stress should show)
- Voice features with openSMILE eGeMAPS (88 features), plus Praat-style features comparable
  to MAEC
- Recording-quality controls (signal-to-noise ratio, sample rate, phone vs. studio)
- **Output:** `segments.parquet`, `voice_features_recent.parquet`

### Week 6: Text baselines and main test
- Text sentiment baselines: Loughran-McDonald dictionary, FinBERT, optional LLM scoring of
  evasiveness and confidence in Q&A answers
- **Main test (Fama-MacBeth regressions):**
  `AbnRet[2,60] ~ voice + SUE + text sentiment + size + book-to-market + momentum + audio quality`
- Incremental out-of-sample R²: text only vs. text + voice
- Walk-forward LightGBM (train on past quarters, predict the next)
- **Portfolio test:** long calm-voice / short stressed-voice each quarter, after 10–20 bps costs
- **Output:** results tables, cumulative return chart

### Week 7: Robustness and showcase
- **Placebo:** shuffle voice features across calls; the effect should vanish
- **Subsamples:** year, sector, size, CEO vs. CFO, prepared vs. Q&A, MAEC vs. recent
- **Multiple-testing corrections** (Benjamini-Hochberg)
- **Jensen showcase:** Senate testimony voice vs. his baseline from NVIDIA earnings calls
- **Output:** robustness table, showcase chart

### Week 8: Write-up
- This README updated with question, data, method, headline chart, results and limitations
- 8–12 page paper-style write-up or blog post
- `make all` reproduces everything from raw data; tests and CI passing

---

## Repository layout

```
earnings-voice-alpha/
├── README.md
├── Makefile                 # make data / index / audit / test / lint / all
├── pyproject.toml           # dependencies (core + optional groups per week)
├── configs/config.yaml      # paths, sample filters, event windows
├── data/                    # gitignored
│   ├── raw/                 # downloaded datasets
│   ├── interim/             # intermediate outputs
│   └── processed/           # analysis-ready tables
├── src/eva/
│   ├── config.py            # typed config loading
│   ├── ingest/              # dataset parsers + call index
│   ├── market/              # prices, factors, abnormal returns, SUE        (week 2)
│   ├── audio/               # transcription, diarization, features          (weeks 4–5)
│   ├── text/                # sentiment baselines                           (week 6)
│   ├── models/              # regressions, walk-forward ML                  (week 6)
│   └── backtest/            # portfolio construction, costs, metrics        (week 6)
├── scripts/                 # one entry point per pipeline stage
├── tests/                   # unit tests (incl. lookahead/timing checks)
├── notebooks/               # exploration only
└── reports/                 # audit report, figures, results
```

---

## Setup

Requires macOS or Linux, [uv](https://docs.astral.sh/uv/) and ffmpeg.

```bash
brew install uv ffmpeg
git clone <this repo> && cd earnings-voice-alpha
uv sync              # creates a Python 3.11 environment with core dependencies
make data            # download MAEC (~270 MB)
make index           # build data/processed/call_index.parquet
make audit           # write reports/data_audit.md
make market          # prices, factors, earnings (~25 min, resumable)
make returns         # abnormal returns, SUE, drift check
make week3           # voice features + pre-registered tests
make test
```

Later weeks install optional dependency groups:

```bash
uv sync --extra audio     # whisper, pyannote, openSMILE, librosa
uv sync --extra text      # torch, transformers (FinBERT)
uv sync --extra models    # scikit-learn, LightGBM, linearmodels, SHAP
```

---

## Tech stack

| Area | Tools |
|---|---|
| Environment | Python 3.11, uv, Make, pytest, ruff, pre-commit |
| Data | pandas, pyarrow / Parquet, DuckDB, Pydantic + YAML config |
| Market data | yfinance, Ken French data library, pandas-market-calendars |
| Audio | mlx-whisper, pyannote.audio, openSMILE (eGeMAPS), librosa, ffmpeg, wav2vec2 (optional) |
| Text | Loughran-McDonald dictionary, FinBERT (transformers + PyTorch), optional LLM scoring |
| Statistics / ML | statsmodels, linearmodels (Fama-MacBeth), scikit-learn, LightGBM, SHAP |
| Backtesting | custom pandas code, quantstats |
| Visualization | matplotlib, seaborn |

---

## Methodology notes

- **Event timing.** MAEC has no call times, so each call is matched to Yahoo's earnings
  release timestamp (within 3 days). Before-open and during-hours releases make day 0 the
  release date; after-close releases make it the next trading day. Unmatched calls are treated
  as after-close, which can only delay day 0. Day 0 is never before the call itself.
- **No lookahead.** Executive-relative features use only *earlier* calls. Factor betas are
  estimated on a window ending 30 trading days before the call. Models are trained only on
  past quarters.
- **Controls voice must beat.** Earnings surprise, transcript sentiment, size, value,
  momentum, and recording quality.
- **Speaker identity.** MAEC speaker labels are anonymous (`Person0`, `Person1`, …), so the
  most-spoken labeled person is used as the main executive.
- **Honest reporting.** A null result ("the published effect doesn't survive modern
  controls") is reported as clearly as a positive one.

---

## Risks and mitigations

| Risk | Mitigation |
|---|---|
| Recent call audio is hard to collect | Use fewer companies; fall back to other academic audio datasets |
| Limited disk space | Compress audio to 16 kHz mono; delete audio after feature extraction |
| Bad recording quality mistaken for stress | Control for audio quality in every test |
| Testing many features finds false positives | Pre-specified main hypotheses; multiple-testing corrections |
| Survivorship bias (delisted stocks missing) | Measure and report coverage; note limitation |
| No real effect exists | Still a rigorous, publishable null result |

---

## References

- Li, Yang, Smyth & Dong (2020). *MAEC: A Multimodal Aligned Earnings Conference Call Dataset
  for Financial Risk Prediction.* CIKM. Data licensed CC BY-SA 4.0.
- Qin & Yang (2019). *What You Say and How You Say It Matters: Predicting Stock Volatility
  Using Verbal and Vocal Cues.* ACL.
- Mayew & Venkatachalam (2012). *The Power of Voice: Managerial Affective States and Future
  Firm Performance.* Journal of Finance.
- Bernard & Thomas (1989). *Post-Earnings-Announcement Drift.* Journal of Accounting Research.
- Fama & French (2015). *A Five-Factor Asset Pricing Model.* Journal of Financial Economics.
