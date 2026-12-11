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

## Design (v3, headline)

| Block | Script | Design |
|---|---|---|
| A | `block_a_fed.py` | Monthly local projections, 2006M1-2026M9, on Jarocinski-Karadi (2020) policy (MP) and information (CBI) shocks in the same regression; 6 lags plus lag augmentation (Montiel Olea and Plagborg-Moller 2021), horizons 0-24. LP-IV per 25 bp of the US 2-year yield, instrumented by the MP shock, with Anderson-Rubin sets (solved analytically, Newey-West h+1) |
| B | `block_b_event.py` | Daily event study of 179 FOMC announcements: rupiah change from the BIS daily rate on date d to d+1, placebo d-1 to d; panel of 17 emerging-market currencies (two-day window, clustered by event); US 2-year yield on the day |
| C | `block_c_state.py` | State-dependent local projections (Ramey-Zubairy design): logistic reserve-cover state (12-month mean of reserves in months of imports, lagged, gamma 1.5) and a high-foreign-ownership dummy (2010M1-2020M2); Newey-West test of the regime difference |
| D | `block_d_bi.py` | Romer-Romer-style BI rule residual (lagged macro, pre-meeting rupiah move to the day before each decision, same-month global variables, fuel-price-hike dummy), scaled to +25 bp; US 2-year yield as placebo. **Descriptive only**: the placebo fails |
| E | `block_e_dndf.py` | Synthetic control for the rupiah's realised volatility, pre 2010M1-2018M10, post 2018M11-2020M1, 16 donors (CNY, TRY, RUB excluded); placebos in space and time; DiD with permutation p-value |

All settings are in `config.yaml`. Shared loaders, data corrections and the
Anderson-Rubin sets are in `common.py`. Robustness: 12 lags, Newey-West without
lag augmentation, sample to 2023, Bauer-Swanson (2023) surprises, Bayesian local
projection; log volatility and the first DNDF window (to 2020M2).

## Key findings

- A one-s.d. Fed policy shock (4.9 bp at the event level) weakens the rupiah by
  0.29% overnight (t = 7.0), about 1.8% per 25 bp of the US 2-year yield. The
  information shock does not move it (0.04, t = 0.7); the placebo window is flat.
- The rupiah is a typical emerging-market currency (8th of 17; deviation from
  the panel mean -0.01, s.e. 0.06), with the same sensitivity before and after
  November 2018.
- BI responds with reserves first (-0.58% after a month per s.d.) and its rate
  later: about +0.41 pp after a year per 25 bp of US yields (AR 90% set 0.13-0.96).
- The rupiah weakens more on impact when reserve cover is thin (difference
  2.51 pp, t = 1.9), and reserves fall more. The high-foreign-ownership period
  shows no amplification.
- No evidence that BI rate surprises strengthen the rupiah (-0.53% on impact,
  90% band -1.23 to 0.18), but the shocks fail the US-yield placebo.
- No evidence that DNDF lowered spot volatility in the first 15 months
  (synthetic-control gap +0.50 pp, placebo p = 0.65; DiD +2.05, p = 0.88).

## Caveats

- The first-stage F of the US 2-year yield on the MP shock is about 10; use the
  Anderson-Rubin sets, not the delta-method bands, for LP-IV inference.
- The delayed monthly depreciation (1.00% after 18 months) does not survive the
  Bauer-Swanson shocks or Bayesian shrinkage. The monthly MP shock also raises
  CPI and lowers the VIX at six months, which suggests leftover information
  content; the announcement-day estimate is the robust result.
- States in block C are not randomly assigned; the foreign-ownership dummy is a
  coarse proxy because monthly holdings data were not reachable.
- The DNDF design has little power: pre-period RMSPE 2.9 against mean volatility
  6.5, fifteen post months, and the launch coincided with a rate hike.
- The block D rule and the block E window were revised after first results
  (both versions are reported). The US CPI for October 2025, never published,
  is interpolated. See the paper's Appendix A and `session_log/`.

## Data

`fetch_data.py` downloads public series into `data/staging/idr/lp/`
(gitignored) and builds `monthly_panel.csv`, `fx_daily.csv` and
`fomc_events.csv`: Jarocinski-Karadi shocks (authors' GitHub update), the
Bauer-Swanson spreadsheet (FRBSF, read with a standard-library xlsx reader),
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
`replicate.py` runs blocks A-E (about 15 seconds; `--only A,C` runs a subset)
and writes `outputs/` (gitignored) with a `research_log.json` of file hashes.
No step uses random draws.

## Working paper

`paper/` holds *Fed Shocks and the Rupiah: Causal Evidence from Local
Projections, High-Frequency Surprises and a Natural Experiment*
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
