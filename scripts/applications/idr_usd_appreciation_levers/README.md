# What would make the rupiah stronger?

Fourth study, after `../idr_usd_determinants_bvar/`, `../idr_usd_lp_causal/` and
`../idr_usd_forecast_realtime/`. Mode C research design. Specification and code were
committed before the first estimate (commit 19ac33f).

| Block | Question | Method |
|---|---|---|
| `block_a_diagnosis.py` | How much of the 2024-26 fall is the rupiah's own? | Daily factor split (dollar, emerging-market, own), betas from 2015-23 |
| `block_b_measures.py` | Did eleven measures since 2023 strengthen it? | Synthetic difference-in-differences against 12 peers at the ECB fixing; placebo dates after similar pressure; Holm |
| `block_c_anchor.py` | What moves its long-run value, and is it undervalued? | Panel dynamic OLS, 19 countries, 2000-2025; pooled mean group check |
| `block_d_posthoc.py` | Checks added after the first results | Regional factor, BI rate cuts, dates for the state-bank rule, twelve versions of the gap |

## Findings

- The rupiah's own part is 15.3 of the 17.3 log-point fall since end-2023 (12.9 after
  allowing for India and the Philippines). Mexico, Brazil and the Philippines have
  own parts of similar size, so "own" does not mean "caused by Indonesia".
- No measure is followed by a detectable appreciation (smallest Holm p = 0.89). The
  off-cycle hike of 9 June 2026 shows a one-day gain of 0.6% relative to peers
  (unadjusted p = 0.02), alongside other steps announced the same day.
- The rupiah is about 10% below its estimated long-run value in 2025 (90% band 6-14%
  for the coefficients, 3-18% with the country and year means). The sign holds in all
  12 versions; the gap is larger by November 2026 if fundamentals are unchanged.
- Long-run drivers have the expected signs, but every resampling band includes zero.

## Caveats

- Only effects of roughly 3.3-4.6% within 20 days are detected reliably (80% power).
  Absence of evidence is not evidence that the measures did nothing.
- The state-bank retention rule is dated at enactment (14 January 2026). Dated when it
  took effect (26 February) it shows -3.3% at 20 days (Holm p = 0.07), but peers fell
  as the US-Iran war began within days. Both are in the paper.
- Undervaluation is not a forecast: a purchasing-power anchor failed in real time in
  the third study.
- Measures respond to pressure, cluster in time and were partly expected.

## Corrected after review

The committed specification took PP 21/2026 for the state-bank rule; it came with
PP 2/2026. The appendix lists this and the other corrections.

## Run

```bash
.venv/bin/python -I scripts/applications/idr_usd_appreciation_levers/fetch_data.py
.venv/bin/python -I scripts/applications/idr_usd_appreciation_levers/replicate.py
(cd scripts/applications/idr_usd_appreciation_levers/paper && latexmk -pdf paper.tex)
```

`fetch_data.py` downloads every input to `data/staging/idr/st/` (gitignored). Tests: `python -I test_levers.py`.
