# What predicts the rupiah? Real-time tests against the random walk

Real-time, pre-registered tests of whether the mechanisms in structural
managed-float models (carry, a purchasing-power anchor, the policy reaction,
global factors, Fed shocks) forecast USD/IDR better than a random walk, on two
daily clocks: the ECB fixing (14:15 Frankfurt, BIS daily series) and Bank
Indonesia's JISDOR. Mode C research design; third study after
`../idr_usd_determinants_bvar/` and `../idr_usd_lp_causal/`.

## Design

`config.yaml` fixes everything before scoring. The configuration file and the
point-forecast code were hashed before the first evaluation run (hashes in
`session_log/`).

| Block | Script | Design |
|---|---|---|
| A | `block_a_point.py` | 13 models on both clocks, h = 1, 5, 20, 60, 120, 250 fixings: random walk, drift, AR(1), local level; rule-based UIP, PPP pull, momentum; direct regressions on carry, PPP gap, global factors (ridge), BI policy, Jarocinski-Karadi Fed shocks; equal-weight combination. Inputs merged as of their release time (UTC). Headline rule: one-sided DM (HLN, Newey-West max(1, ceil(1.5h))) Holm-adjusted across 12 challengers < 0.05; Clark-West, Giacomini-White (stress, trend) and the MCS alongside. Look-ahead check by truncating the data |
| B | `block_b_density.py` | Five band methods around the random walk and the combination (Gaussian EWMA, empirical recent/all errors, GARCH(1,1)-t, Gaussian with drift uncertainty): coverage, CRPS, PIT tests |
| C | `block_c_clocks.py` | JISDOR vs the same-day ECB-time rate, 2013-2026: variance split, pass-through to JISDOR over 1-5 fixings and ECB reversal by period; 08:30 WIB nowcast of the next fixing; FOMC responses on both clocks |
| D | `block_d_bvar.py` | Monthly 7-variable Minnesota BVAR (lambda 0.2, 6 lags, from 2005M7), expanding, 203 origins from 2010M1, ragged edge filled by a conditional forecast on the month's market data; against the monthly random walk at 1-24 months |
| E | `block_e_register.py` | Registered forecasts from the last fixing on each clock: random-walk point, lowest-CRPS bands, challengers as shadow forecasts, SHA-256, promotion rule; `--score` scores a register against newly staged data |

## Key findings

- No challenger beats the random walk under the headline rule on either clock
  (ECB: 4,848 origins from 2008; JISDOR: 2,779 from 2015). Best one-year relative
  MAE: UIP 0.947 (ECB), combination 0.851 (JISDOR, Holm p 0.18).
- UIP's gain is a drift proxy: 0.87 in calm periods, 1.18-1.21 in stress and
  trend. The PPP anchor forecasts appreciation and is 1.65-1.67 times the random
  walk's one-year error in 2022-2026.
- Bands from the 250 most recent errors cover 0.54 of one-year outcomes at a
  nominal 0.95 (ECB); bands from all past errors, GARCH-t and Gaussian with drift
  uncertainty stay at 0.89-1.00.
- Timing: outside 2013 the Jakarta-to-Frankfurt gap carries about half of
  JISDOR's daily variance and passes 0.90 (2014-18) and 0.80 (DNDF) into the next
  fixing, fully within 3-5 fixings, with no ECB reversal; taper 2013: 0.13.
  The 08:30 WIB nowcast cuts the next-fixing MAE by 25% (relative MAE 0.62-0.86
  in every year 2015-2026).
- FOMC: a 1 s.d. policy shock moves the first JISDOR fixing 0.20% and the first
  ECB fixing 0.34%; the clocks agree one fixing later.
- The monthly BVAR is 1.02-1.14 times the random walk's error (no rejection);
  ignoring the ragged edge raises the one-month ratio to 1.61. Post hoc: the
  end-of-month fixing beats the monthly average as a random-walk forecast
  (0.71 at one month).
- Register of 13 December 2026: ECB clock one-year random walk 18,398 (95% band
  16,714-20,253); JISDOR 18,375 (17,633-20,854).

## Caveats

- Final-vintage data for monthly series (Indonesian CPI is rarely revised;
  reserves are). Availability rules are conservative where release times are
  unknown.
- JISDOR from 2024 is the mid of BI's transaction rates for the next business
  day, which matched all 70 independently reported fixings checked (2025-26).
- Long-horizon samples have few independent outcomes; period and regime splits
  are descriptive.
- Code for blocks B-E was written after the pre-registration hash, within the
  configuration; departures and post hoc analyses are listed in the paper's
  Appendix B and in `session_log/`.

## Data

`fetch_data.py` downloads public series into `data/staging/idr/fc/` (gitignored):
BIS SDMX (daily rates for 14 currencies, monthly rupiah, CPI, BI policy rate),
FRED (VIX, Treasury yields, EFFR, Brent, US CPI, reserves) and the
Jarocinski-Karadi shocks (authors' update). The JISDOR fixings are copied once
from user-supplied files: Bank Indonesia's JISDOR export (2013-2023) and the
2024-2026 series with its checks.

## How to run (from the repository root)

```bash
.venv/bin/python -I scripts/applications/idr_usd_forecast_realtime/fetch_data.py --jisdor-xlsx PATH --package-dir PATH
```

```bash
.venv/bin/python -I scripts/applications/idr_usd_forecast_realtime/replicate.py
```

`replicate.py` runs blocks A-D (about 2.5 minutes; `--only C,D` runs a subset)
and writes `outputs/` (gitignored) with `replicate_log.json` of file hashes.
Block E writes a new register file and runs only with `--register`.

## Working paper

`paper/` holds *What Predicts the Rupiah? Real-Time Tests of Structural
Mechanisms against the Random Walk* (December 2026) (`paper/paper.pdf`).
`paper/make_figures.py` reads `outputs/` and `register/` and writes every
figure, table and in-text number (`paper/numbers.tex`).

```bash
.venv/bin/python -I scripts/applications/idr_usd_forecast_realtime/paper/make_figures.py
```

```bash
cd scripts/applications/idr_usd_forecast_realtime/paper && latexmk -pdf paper.tex
```

Session records: `session_log/` (`session_research_log.json`, its summary
`research_log.md`, and `run_state.json`).
