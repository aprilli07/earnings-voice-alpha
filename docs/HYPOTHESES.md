# Pre-registered hypotheses

Written and committed **before** any voice feature was compared with any stock outcome.
The git timestamp of this file is the record. Anything not listed under "Primary tests" is
exploratory and is reported as such.

## What the data looks like (checked before writing this)

- MAEC sentences are **executives' answers during Q&A** only (analyst questions and prepared
  remarks are excluded). About 2.5 executives per call; the most-spoken one has ~68% of the
  speaking time.
- Speaker IDs are anonymous and reset every call, so "an executive's normal voice" is measured
  as **the company's earlier calls**.
- 32% of calls have no speaker labels.

## Voice measure (fixed in advance)

**Sentence filter:** keep sentences with audio length ≥ 1 second and mean pitch between 60 and
400 Hz (removes fragments and pitch-tracking errors).

**Per-call features:** mean over all kept executive sentences in the call of:

| Feature (MAEC column) | Stress direction |
|---|---|
| Mean pitch (`mean_pitch`) | higher = more stress |
| Within-sentence pitch variability (`standard_deviation`) | higher = more stress |
| Jitter (`jitter_local`) | higher = more stress |
| Shimmer (`shimmer_local`) | higher = more stress |
| Harmonics-to-noise ratio (`mean_hnr`) | **lower** = more stress |
| Voice breaks (`degree_of_voice_breaks`) | higher = more stress |

**Vs. normal:** for each feature, the deviation of this call from the mean of the same
company's *earlier* in-sample calls, divided by the feature's pooled within-company standard
deviation. Requires at least one earlier call. Only earlier calls are used, never later ones.

**Vocal Stress Index (VSI):** the average of the six signed deviations (HNR sign flipped), so
higher VSI = the executives sound more stressed than this company usually does.

## Primary tests (exactly three)

All are OLS regressions with calendar-quarter fixed effects and standard errors clustered by
company. Significance threshold after Bonferroni correction: **p < 0.05 / 3 = 0.0167**.

| ID | Outcome | Prediction | Controls |
|---|---|---|---|
| **H1** | Post-call volatility: log std. of daily returns, trading days +2 to +21 | VSI **raises** volatility | log pre-call volatility (days −60 to −6), abs. SUE, market beta |
| **H2** | Immediate reaction: factor-adjusted CAR, days 0 to 1 | VSI **lowers** the reaction | SUE decile (within quarter), market beta |
| **H3** | Drift: factor-adjusted CAR, days +2 to +60 | VSI **lowers** drift | SUE decile (within quarter), market beta |

**Why H1 is the main bet:** prior work (Qin & Yang 2019; Li et al. 2020) found vocal cues
predict volatility. Week 2 showed no earnings drift in this sample, so H3 faces the highest bar.

## Exploratory (reported, but not used to claim a result)

- Each of the six features separately; speaking rate (words per second)
- Main-speaker-only VSI (calls with speaker labels)
- Raw feature levels instead of vs.-normal deviations
- Other windows: CAR [2,5], [2,20]; volatility over other horizons
- Market-adjusted instead of factor-adjusted returns
- Subsamples by year and by number of earlier calls

## Planned later checks (weeks 6–7)

- Add text sentiment and size/value/momentum controls to H1–H3
- Placebo: shuffle VSI across calls within quarter
- Replicate on recent (2023–2026) calls with raw audio
