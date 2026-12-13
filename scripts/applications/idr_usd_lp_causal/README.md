# Fed shocks and the rupiah: local projections and causal inference

Monthly and daily evidence on how US monetary policy moves the rupiah, when the
rupiah is most exposed, and whether Bank Indonesia's tools offset the effect.
Mode C research design. It revisits the questions of the companion BVAR study
(`../idr_usd_determinants_bvar/`) with designs that do not rely on a structural
VAR: high-frequency Fed shocks, local projections, weak-instrument-robust
inference, a policy-rule residual and a synthetic control.

## Question

How much does a Fed policy surprise move USD/IDR, and is that different from a
Fed information surprise? When is the rupiah more exposed? Do BI rate surprises
or the November 2018 launch of domestic non-deliverable forwards (DNDF) change
the picture?

## Design (v4, revised after review; headline)

| Block | Script | Design |
|---|---|---|
| A | `block_a_fed.py` | Monthly local projections, 2006M1-2026M9, on Jarocinski-Karadi (2020) policy (MP) and information (CBI) shocks in the same regression, with lags of both shocks in every equation (taken from the full shock series from 2004); 6 lags plus lag augmentation (Montiel Olea and Plagborg-Moller 2021), horizons 0-24. Responses scaled by the US 2-year yield (LP-IV, MP shock as instrument): point estimates, delta-method bands and Anderson-Rubin sets all from the same horizon-specific first stage (Newey-West h+1) |
| B | `block_b_event.py` | Daily event study of 179 FOMC announcements with windows built from release and fixing times: the BIS daily rupiah is the ECB reference rate (Frankfurt, about 14:15), so each window runs from the last fixing at or before the release to the next fixing; placebo = the two fixings before. Restricted sample (release after 14:30 Frankfurt on the pre-fixing date, consecutive fixings), Bauer-Swanson (2023) comparison on the 143 common dates, post-Nov-2018 interaction; panel of the 13 ECB-sourced currencies (same windows) and of 17 currencies (two-day window), clustered by event |
| C | `block_c_state.py` | State-dependent local projections (Ramey-Zubairy design): logistic reserve-cover state (12-month mean of reserves in months of imports, lagged, gamma 1.5) and a high-foreign-ownership dummy (2010M1-2020M2); comparison at the observed 25th and 75th percentiles of cover (6.83 and 8.41 months), Newey-West; crisis-exclusion checks (GFC, COVID, both, all four shaded episodes); horizons reported to 6 months |
| D | `block_d_bi.py` | Romer-Romer-style BI rule residual (lagged macro, pre-meeting rupiah move to the day before each decision, same-month global variables, fuel-price-hike dummy), scaled to +25 bp; US 2-year yield as placebo. **Descriptive only**: the placebo fails |
| E | `block_e_dndf.py` | Synthetic control for the rupiah's realised volatility, pre 2010M1-2018M10, post 2018M11-2020M1, 16 donors (CNY, TRY, RUB excluded); placebos in space and time; DiD with permutation p-value; version without the launch month |

Blocks D and E are reported in the paper's appendices. All settings are in
`config.yaml`. Shared loaders, data corrections, the shock-history builder and
the Anderson-Rubin sets are in `common.py`. Robustness: 12 lags, Newey-West without
lag augmentation, sample to 2023, Bauer-Swanson (2023) surprises, Bayesian local
projection; log volatility and the first DNDF window (to 2020M2).

## Key findings

- A one-s.d. Fed policy shock (4.9 bp at the event level) weakens the rupiah by
  0.29% between the fixings that bracket the announcement (s.e. 0.04, t = 6.7,
  179 announcements), or about 1.8% for a surprise that raises the US 2-year
  yield by 25 bp. The same
  0.29 holds in the restricted sample (n = 165); the placebo is 0.04 (t = 1.2).
- On the 143 announcements to December 2023 that both shock series cover:
  Jarocinski-Karadi 0.29 (0.05), Bauer-Swanson orthogonalised 0.20 (0.06),
  unadjusted 0.26 (0.04).
- The information-shock coefficient, 0.05 (0.05), is imprecise. The rupiah's
  sensitivity after November 2018 differs from before by -0.03 (90% interval
  -0.21 to 0.14).
- The rupiah is a typical ECB-fixed emerging-market currency: 9th of 13, deviation
  from the panel mean -0.05 (s.e. 0.05); -0.01 (0.06) in the 17-currency two-day
  panel.
- Monthly: reserves fall early (-0.59% after a month per s.d.; 90% band -1.13 to
  -0.05) and the BI rate rises later (+0.11 pp after 18 months). The
  intervention proxy is too noisy to say whether the reserve fall is dollar
  sales. The delayed depreciation (1.00% after 18 months) is secondary.
- Scaled by the US 2-year yield (first-stage F 9.2-12.9 by horizon): the BI rate
  rises 0.40 pp after a year per 25 bp (AR 90% set 0.07-0.99).
- At the 25th rather than the 75th percentile of reserve cover the rupiah
  weakens 1.28 pp more on impact (t = 2.3). The difference falls to 0.39
  (t = 1.1) without the GFC and COVID months and to 0.09 without COVID alone,
  so it rests on the onset of COVID-19.
- Appendices: BI rule residuals fail the US-yield placebo (descriptive only); the
  DNDF synthetic-control gap is +0.50 pp (p = 0.65), +0.19 without November
  2018 (p = 0.47), and inconclusive.

## Caveats

- The first-stage F is about 10; use the Anderson-Rubin sets for inference on
  the scaled responses. They are responses to a Fed shock scaled by its
  two-year-yield response, not effects of US yields as such.
- The delayed monthly depreciation does not survive the Bauer-Swanson shocks or
  Bayesian shrinkage, and the monthly MP shock raises CPI and lowers the VIX at
  six months; the announcement-day estimate is the robust result.
- The state-dependent design has 126 regressors on 243 months and is unstable
  beyond six months. States are not randomly assigned, and the
  foreign-ownership dummy is a coarse proxy.
- The DNDF design has little power and the launch coincided with a rate hike.
- Several choices were revised after seeing results (block D rule, block E
  window, and the review revisions of December 2026: event windows, first
  stage, shock histories, observed-quartile comparison); all versions are
  reported in the paper's Appendix A and `session_log/`. The US CPI for
  October 2025, never published, is interpolated.

## Data

`fetch_data.py` downloads public series into `data/staging/idr/lp/`
(gitignored) and builds `monthly_panel.csv`, `fx_daily.csv` and
`fomc_events.csv`: Jarocinski-Karadi shocks (authors' GitHub update), the
Bauer-Swanson spreadsheet (FRBSF, monthly and event sheets, read with a standard-library xlsx reader),
BIS SDMX (daily exchange rates for 20 currencies, BI policy rate, CPI), IMF
(commodity terms of trade, FX-intervention proxy), FRED (US series, Indonesian
reserves and imports) and Bank Indonesia's monthly CDS from 2014 via the CSIS
registry page. Everything is public. The pre-2014 CDS series of the companion
study is not used.

## How to run (from the repository root)

```bash
.venv/bin/python scripts/applications/idr_usd_lp_causal/fetch_data.py
```

```bash
.venv/bin/python scripts/applications/idr_usd_lp_causal/replicate.py
```

`fetch_data.py` keeps raw files already in the staging folder; add `--refresh`
to download again or `--build-only` to rebuild the staged files offline.
`replicate.py` runs blocks A-E (about 20 seconds; `--only A,C` runs a subset)
and writes `outputs/` (gitignored) with a `research_log.json` of file hashes.
No step uses random draws.

## Working paper

`paper/` holds *Fed Policy Surprises and the Rupiah: Announcement-Day Evidence
and Monthly Responses* (revised December 2026)
(`paper/paper.pdf`). `paper/make_figures.py` reads `outputs/` and writes every
figure, table and in-text number (`paper/numbers.tex`). Rebuild after
`replicate.py`; the second command needs a TeX distribution with `latexmk`.

```bash
.venv/bin/python scripts/applications/idr_usd_lp_causal/paper/make_figures.py
```

```bash
cd scripts/applications/idr_usd_lp_causal/paper && latexmk -pdf paper.tex
```

Session records (decisions, user confirmations, revisions, disposition):
`session_log/` (`session_research_log.json`, its summary `research_log.md`,
and `run_state.json`).
