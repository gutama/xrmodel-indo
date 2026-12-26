# What would make the rupiah stronger?

Fourth study, after `../idr_usd_determinants_bvar/`, `../idr_usd_lp_causal/` and
`../idr_usd_forecast_realtime/`. Mode C research design. Specification and code were
committed before the first estimate (commit 19ac33f).

| Block | Question | Method |
|---|---|---|
| `block_a_diagnosis.py` | How much of the 2024-26 fall is the rupiah's own? | Daily factor split (dollar, emerging-market, own), betas from 2015-23 |
| `block_b_measures.py` | Did eleven measures since 2023 strengthen it? | Synthetic difference-in-differences against 12 peers at the ECB fixing; placebo dates after similar pressure; Holm |
| `block_c_anchor.py` | What moves its long-run value, and is it undervalued? | Panel dynamic OLS, 19 countries, 2000-2025; pooled mean group check |
| `block_d_posthoc.py` | Checks added after the first results | Regional factor, package placebos, BI rate cuts, eleven versions of the gap |

## Findings

- The rupiah's own part is 15.3 of the 17.3 log-point fall since end-2023 (12.8 after
  allowing for India and the Philippines). Mexico, Brazil and the Philippines have
  own parts of similar size, so "own" does not mean "caused by Indonesia".
- No measure is followed by a detectable appreciation (smallest Holm p = 0.89). The
  off-cycle hike of 9 June 2026 shows a one-day gain of 0.6% relative to peers
  (unadjusted p = 0.02).
- The rupiah is about 10% below its estimated long-run value in 2025 (90% band 6-14%),
  more by November 2026 if fundamentals are unchanged. The sign holds in all variants.
- Long-run drivers have the expected signs, but every resampling band includes zero.

## Caveats

- Only effects of roughly 2-3.5% within 20 days are detectable. Absence of evidence is
  not evidence that the measures did nothing.
- Undervaluation is not a forecast: a purchasing-power anchor failed in real time in
  the third study.
- Measures respond to pressure, cluster in time and were partly expected.
- The gap's bands cover coefficient uncertainty only.

## Run

```bash
.venv/bin/python -I scripts/applications/idr_usd_appreciation_levers/fetch_data.py
.venv/bin/python -I scripts/applications/idr_usd_appreciation_levers/replicate.py
(cd scripts/applications/idr_usd_appreciation_levers/paper && latexmk -pdf paper.tex)
```

`fetch_data.py` writes to `data/staging/idr/st/` (gitignored) and needs the public
monthly CDS file staged by the first study. Tests: `python -I test_levers.py`.
