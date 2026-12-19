# What predicts the rupiah? Real-time tests against the random walk

A pre-registered historical comparison and separate timing checks of whether the mechanisms in structural
managed-float models (carry, a purchasing-power anchor, the policy reaction,
global factors, Fed shocks) forecast USD/IDR better than a random walk, on two
daily clocks: the ECB fixing (14:15 Frankfurt, BIS daily series) and Bank
Indonesia's JISDOR. Mode C research design; third study after
`../idr_usd_determinants_bvar/` and `../idr_usd_lp_causal/`.

## Timing corrections (19 December 2026)

The main tables and 13 December registration preserve the original run at
`1f7872d`. The Fed data in that run use a full-sample transformation. Treat the
numbers below as historical estimates. The adjusted winner test, split DNDF
results and chronology-matched estimates await the original staged data.
Appendix C describes the corrections and reports a separate Fed input audit.

The default run writes to `outputs/recursive/`. The original config and log
are immutable records of the original design. These post hoc changes apply
in code on top of that design.

- A computes Fed predictors from the [raw event surprises](https://github.com/marekjarocinski/jkshocks_update_fed)
  from 1990, using an expanding uncentred PC and median rotation. After 29
  initial observations each new estimate is frozen. The availability proxy
  waits 24 hours and 25 minutes, allowing for the upstream thin-trading extension.
  The source series are single-vintage. A missing later meeting supplies no
  measured innovation. The released shock series remains in the event study.
  The check rebuilds the panel and filter at four truncated origins per clock.
  `a_eval.csv` recomputes Holm adjustment. `a_no_fed.csv` substitutes the
  seven-member combination for the eight-member model in a separate 12-model
  challenger family. Fallback flags are now horizon-specific.
- The forecast origin is 10:15 WIB before 5 April 2021, then 16:30 until
  31 March 2026 and 15:30 thereafter. The assigned window ends are 09:45,
  16:00 and 15:00. The middle period uses the later bound during pandemic
  adjustments. See [BI's 2021 announcement](https://www.bi.go.id/id/publikasi/ruang-media/news-release/Pages/sp_233021.aspx)
  and [PADG 7/2026](https://www.bi.go.id/id/fungsi-utama/moneter/informasi-kurs/Documents/FAQ_JISDOR_Bahasa.pdf).
- C retains the pooled DNDF period and adds `dndf_morning` and `dndf_extended`
  for variance shares, pass-through, reversal and nowcasts. The 08:30 exercise
  uses lagged data only. `c_fomc_events.csv` records the actual alignment under
  the assigned fixing times. `c_fomc_matched.csv` requires equal baseline dates
  and Jakarta first on each same-date pair through the specified horizon.
- Each new registration uses a unique UTC timestamp and exclusive file creation.
  All 13 models get the RW-selected band method with their own point and residual
  history. Scoring verifies the accompanying JSON digest. This catches accidental
  file changes, while the committed version provides the historical reference.
  Promotion evaluation keeps the earliest registered row per origin, excludes
  missing legacy bands and reports eligibility without changing the official model.

## Original design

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

## Original findings (before timing corrections)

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
  ECB fixing 0.34%; the estimated difference shrinks one fixing later. Event order varies.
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
and writes `outputs/recursive/` (gitignored) with `replicate_log.json` of file hashes.
Block E writes a new register file and runs only with `--register`.

After an earlier checkout, rerun `fetch_data.py` without `--refresh` to add the
raw Fed surprises while preserving existing inputs. With the original staged
inputs, run the following from the application directory. The A+C command
generates the supplemental tables and leaves the historical tables untouched.

```bash
python -I test_forecast.py
python -I replicate.py --only A,C
(cd paper && latexmk -pdf -g paper.tex)
```

The independent input check takes two files from the upstream Fed repository.

```bash
python -I fed_shocks.py source_data/fomc_surprises_jk.csv shocks_fed_jk_t.csv
```

For prospective use, refresh the staged inputs including the JISDOR source,
run A and B together with E, then score as new outcomes arrive.

```bash
python -I replicate.py --only A,B,E --register
python -I block_e_register.py --score register/register_2026-12-13.csv
python -I block_e_register.py --promotion register/register_*.csv
```

## Working paper

`paper/` holds *What Predicts the Rupiah? Testing Structural
Mechanisms against the Random Walk* (December 2026) (`paper/paper.pdf`).
`paper/make_figures.py` reads the historical `outputs/` from commit `1f7872d` and the verified 13 December register. It regenerates the original figures, tables and numbers (`paper/numbers.tex`).

```bash
.venv/bin/python -I scripts/applications/idr_usd_forecast_realtime/paper/make_figures.py
```

```bash
cd scripts/applications/idr_usd_forecast_realtime/paper && latexmk -pdf paper.tex
```

Session records: `session_log/` (`session_research_log.json`, its summary
`research_log.md`, and `run_state.json`).
