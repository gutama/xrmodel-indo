# What drives USD/IDR, and what can Bank Indonesia do about it?

Quarterly small-open-economy Bayesian VAR for Indonesia, 2006Q1-2026Q2, with
non-resident portfolio flows (bonds and equities) and the 5-year sovereign CDS
spread among the determinants of the rupiah-dollar rate. Mode C research design
(open question, no single source paper).

## Question

Which shocks move USD/IDR, how much of its variation is global rather than
domestic, and which policy levers (the BI policy rate, FX intervention) move it?

## Specification (v2, headline)

| Item | Choice |
|---|---|
| Model | Minnesota BVAR in log-levels (x100), 2 lags, quarterly averages |
| Prior | lambda_1 = 0.26 (GLP 2015 marginal-likelihood optimum), lambda_2 = 0.5, lambda_3 = 1, sum-of-coefficients and initial-observation priors (mu = delta = 1) |
| Global block | US 2y yield, VIX, broad USD index, Indonesia's commodity terms of trade; block-exogenous (Indonesia does not feed back) |
| Domestic block | real GDP, CPI (SA), BI policy rate (spliced at the 2016 instrument switch), bond and equity portfolio inflows (% of GDP), sovereign CDS 5Y, USD/IDR, FX reserves |
| Identification | Zero and sign restrictions (Arias, Rubio-Ramirez and Waggoner 2018) on impact and one quarter; domestic shocks have no impact on the global block; global block recursive |
| Domestic shocks | BI tightening, portfolio outflow, domestic demand, domestic supply, BI FX sales (indicative: rupiah sign imposed), three unrestricted "other" shocks |
| Draws | 1,000 accepted draws with parameter uncertainty (acceptance about 0.06%) |

v1 (`config_v1_no_cds.yaml`) is the 11-variable version without the CDS.
Two sensitivities sit alongside the unchanged baseline, both added after first
results failed a check:

- **Fix A** (`--set identification.extra_zero_impact='{bi_tightening: [gdp, cpi]}' --tag sens_bi_timing`):
  no same-quarter effect of a BI shock on GDP and prices. Its magnitudes lead for BI-hike numbers.
- **Fix B** (`--set identification.foreign_scheme=signs --tag sens_foreign_signs`):
  a sign-identified global block that separates Fed tightening from US growth news.
  The direct joint run accepts only 83 of 2 million rotations, so the reported fix B
  (`outputs/v2_sens_foreign_signs_matched/`) is built from the baseline's 1,000 accepted
  draws. Each draw gets 100 global rotations, and those that pass fix B's signs are kept.
  This keeps the joint posterior's weighting of parameter draws by both the global and
  the domestic acceptance rates. Sampling the global block alone drops the domestic
  weight; it is kept only as a comparison and gives nearly the same answers.

## Key findings

- About half of the rupiah's forecast-error variance is global (47-49% from one
  quarter to five years ahead); the broad dollar alone accounts for 26-27% at
  short horizons. A 2.6% dollar rise weakens the rupiah by 2.2% after a quarter.
- Global risk-off (VIX up about 25%) weakens the rupiah by 1.3-1.6% for two
  quarters, with bond outflows of about 0.7% of GDP and a 15% CDS rise.
- Fed tightening (fix B) weakens the rupiah by 1.1-1.4%; US yield rises driven by
  growth news leave it broadly unchanged.
- FX sales of 1% of reserves go with a rupiah about 0.7% stronger (direction imposed).
- Portfolio outflows are the clearest domestic channel: an outflow of 1% of GDP
  weakens the rupiah by about 1.75% after a quarter and is met by reserve sales,
  not by the policy rate.
- No reliable effect of BI rate hikes on the rupiah in any specification. The
  baseline BI shock's GDP effect is implausibly large; fix A gives plausible
  magnitudes (GDP trough about -0.2% per 25 bp).

## Caveats

- Domestic variance shares are set-identified: each ranges from under 1% to 15-20%,
  and the medians mostly reflect the uniform prior over rotations.
- Global-shock impact bands have zero width because the error covariance is held
  fixed in parameter draws (block-exogeneity path), so they understate uncertainty.
- Fat-tailed residuals (2008Q4, 2020Q2); quarterly averages blur within-quarter reactions.
- Some residual autocorrelation remains in the US yield, commodity terms-of-trade and BI rate
  equations. Three lags remove it in the US yield and BI rate equations and give the lowest
  global share (42% at one year, 35% at five years), so the global half may be somewhat
  overstated at long horizons; rupiah responses barely change.
- The FX-sales shock's rupiah direction is imposed; only its size is informative.
- Two revisions (fixes A and B) followed first results; bands are conditional on that search.

## Data

`fetch_data.py` downloads from public sources (BIS SDMX, IMF data portal, FRED,
the CSIS registry page that embeds Bank Indonesia's monthly CDS series) and
registers the panel as `idr_quarterly`. The CDS before 2014 is a quarterly series
from an internal Bank Indonesia model, supplied by the author. **It is not public and
not distributed**: place it at
`data/staging/idr/user_cds_quarterly.csv` (columns `quarter,cds_5y_bp`; one row per quarter from `2000Q1` to `2013Q4`, spread in basis points) before running.

## How to run (from the repository root)

```bash
python scripts/applications/idr_usd_determinants_bvar/fetch_data.py
```

```bash
python scripts/applications/idr_usd_determinants_bvar/replicate.py
```

```bash
python scripts/applications/idr_usd_determinants_bvar/replicate.py --config config_v1_no_cds.yaml
```

```bash
python scripts/applications/idr_usd_determinants_bvar/run_sensitivities.py --jobs 3
```

```bash
python scripts/applications/idr_usd_determinants_bvar/report.py
```

Each `replicate.py` run writes to `outputs/<version>[_<tag>]/`. `run_sensitivities.py`
reruns fixes A and B (including the matched fix B and, for comparison, fix B sampled
on the global block alone) and the
seven robustness runs (tighter prior, pre-COVID sample, 1 and 3 lags, VIX ordered
first, bond and equity outflows split, domestic shocks in reverse order).
`report.py` reads them all and writes `outputs/report.html` and
`outputs/research_log.md`; runs that are missing are listed in the robustness note.
With about 0.06% of rotations accepted, each 1,000-draw run takes tens of minutes.
Session records (decisions, user confirmations, disposition): `session_log/`
(`session_research_log.json`, its summary `research_log.md`, and `run_state.json`).
The full report is `outputs/report.html` after running the steps above.

## Working paper

`paper/` holds a standalone working paper built on these runs: *What Moves the
Rupiah? Global Shocks, Portfolio Flows and the Limits of Policy in Indonesia*
(`paper/paper.pdf`). `paper/make_figures.py` reads the saved runs in `outputs/` and
writes every figure (`paper/figures/`), table (`paper/tables/`) and number quoted in
the text (`paper/numbers.tex`). After the runs above, rebuild it with these two
commands. The first needs matplotlib; the second needs a TeX distribution with
`latexmk`.

```bash
python scripts/applications/idr_usd_determinants_bvar/paper/make_figures.py
```

```bash
cd scripts/applications/idr_usd_determinants_bvar/paper && latexmk -pdf paper.tex
```
