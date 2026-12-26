# Does credibility move the rupiah?

Fifth study, after `../idr_usd_appreciation_levers/`, whose estimators and downloader it
imports. Mode C research design. The specification was committed before the first estimate
(commit f92cc11); `session_log/design_precision.md` records why the first draft changed.

| Block | Question | Main test |
|---|---|---|
| `block1_mix.py` | Do currencies fare worse after rate increases made while central bank claims on government are rising? | Panel local projections, 18 economies, difference at 6 months, wild cluster bootstrap |
| `block2_news.py` | Does the rupiah fall on adverse credibility news? | Mean 5-day effect of nine events against 12 weighted peers, placebo dates |
| `block3_gap.py` | Do central bank claims explain the undervaluation? | Change in the 2025 gap when claims are added, country bootstrap |
| `power.py` / `posthoc.py` | Precision before estimation / checks added afterwards | |

## Findings

- Policy mix: no detectable difference (-0.3%, 90% interval -3.0 to 2.4).
- News: the rupiah weakens 0.47% on the first trading day after adverse news (0.29 to 0.61,
  p < 0.001), not after neutral news. After five days, the main test, it is 0.46%
  (unadjusted p = 0.04, Holm p = 0.13), so not established by the preset standard.
- Central bank claims: change the 2025 gap by -0.2 points (-1.3 to 2.5). Governance scores
  make the rupiah look more undervalued, not less; descriptive only.

## Caveats

- Block 1 could miss differences below about 3%, and Brazil supplies 48 of 116 cases.
  It shows associations, not causes.
- Nine events in 14 months, some near other shocks. Some market reactions had been seen in
  press reports before the event list was fixed.
- By the IMF series, BI's claims on government hardly grew in 2026, so the 2026 increases
  count as made with steady claims.

## Run

```bash
.venv/bin/python -I scripts/applications/idr_usd_credibility/fetch_data.py
.venv/bin/python -I scripts/applications/idr_usd_credibility/replicate.py
(cd scripts/applications/idr_usd_credibility/paper && latexmk -pdf paper.tex)
```

Inputs go to `data/staging/idr/cr/` (gitignored). Tests: `python -I test_credibility.py`.
