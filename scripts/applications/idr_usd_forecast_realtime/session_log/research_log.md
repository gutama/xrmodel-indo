# Research log: real-time forecasts of USD/IDR (structural mechanisms vs the random walk)

## Versions

- **v1** (2026-12-13T08:09:37Z): current; pre-registered design

## Decisions by stage

### triage (iteration 1, 2026-12-13T08:09:37Z)

- Inputs: User request 2026-12-13: fetch latest main, study an uploaded technical model note pair (rupiah simulator diagnosis and rethink) with its reproducibility package, prepare a third paper
- Outputs: Mode C (research design); dictionary has no exchange-rate forecast-evaluation entry
- Decision: Mode C: the notes are inspiration, not a paper to replicate (source: parametric; confirmed by user). Rationale: No named method with a dictionary entry; open research design. Alternatives: ['Mode B on the notes'].
- Flag: The user asked that the two notes not be cited; the paper cites only the underlying public sources

### model_selection (iteration 1, 2026-12-13T08:09:37Z)

- Inputs: Insights from the notes: closure (anchor + controller + endogenous carry) caused a systematic appreciation bias; information timing (ECB fixing after JISDOR) is the only robust gain; late-2026 depreciation not global; sqrt(h) bands undercover in trends. Agent check on the package data: ECB-JISDOR gap carries ~40% of daily variance, next-day pass-through 0.84 (se 0.06), no catch-up, no ECB reversal
- Outputs: Design A confirmed by the user: real-time tests of structural mechanisms against the random walk on two clocks, with a two-clocks block on JISDOR 2013-2026
- Decision: Design A with block C (two clocks) on JISDOR 2013-2026 (source: user; confirmed by user). Rationale: Data in hand; continuous with papers 1-2; JISDOR history supplied by the user. Alternatives: ['B: two clocks as main paper (folded in as block C)', "C: test the simulator's defence-fatigue thesis (BI shocks failed placebo in paper 2)"].

### specification (iteration 1, 2026-12-13T08:09:37Z)

- Inputs: config.yaml (pre-registered)
- Outputs: Targets: log USD/IDR at the ECB fixing (2004-2026, origins from 2008-01-02) and JISDOR (2013-2026, origins from 2015-06-01); h = 1, 5, 20, 60, 120, 250 business days; 13 point models; 5 band methods; block C two clocks; block D monthly BVAR; block E registered forecasts
- Decision: Information sets by availability time (UTC as-of merge): ECB rates at 16:00 CET, JISDOR at 16:30 WIB (15:30 from Apr 2026), US closes at 17:00 ET, EFFR next business day 09:00 ET, BI rate on its BIS effective date at 16:00 WIB (dates match announcement days 2024-26), monthly macro from the first day of m+2 (source: parametric; not separately confirmed). Rationale: Market data are observable at their close; releases at publication; conservative where unknown. Alternatives: ['publication-lag rules of the FRED vintages'].
- Decision: Mechanism challengers, one mechanism each: uip, ppp_pull (10-year anchor, 3-year half-life), momentum (20-day lookback, 20-day decay), carry_reg, ppp_reg, global_ridge (alpha 10), policy_reg, fed_reg (JK shocks, 20-day window, expanding), and their equal-weight combination; benchmarks rw, drift(250), AR(1)(500), local level(500) (source: parametric; not separately confirmed). Rationale: Each encodes a mechanism of structural managed-float models; rule-based versions have no estimated coefficient; constants from the literature (PPP half-life 3-5 years) or the notes' benchmark settings. Alternatives: ['Taylor-rule fundamentals', 'kitchen-sink regression'].
- Decision: Headline rule: a challenger beats the random walk only if its one-sided DM p (NW lag max(1, ceil(1.5h)), HLN) is below 0.05 after Holm adjustment across challengers at that horizon; Clark-West, Giacomini-White (stress, trend) and the MCS (alpha 0.10, Tmax, block bootstrap) reported alongside (source: parametric; not separately confirmed). Rationale: Many models, horizons and subsamples; overlapping origins.
- Decision: Report the Aug-Oct 2013 JISDOR-ECB divergence as its own subperiod in block C (taper_2013) and show pass-through with and without it; monthly BVAR uses an ECB-time DXY proxy, starts 2005-07 (first BI rate) with first origin 2010-01 (source: data-driven; not separately confirmed). Rationale: Found in data checks before any estimation: JISDOR lagged the ECB-time rate by up to 4-5% both ways; broad-dollar monthly series starts only in 2006. Alternatives: ['drop 2013'].

### data (iteration 1, 2026-12-13T08:09:37Z)

- Inputs: fetch_data.py: BIS daily (14 currencies), BIS monthly rupiah and CPI, BIS daily BI rate, FRED (VIX, 2y, 10y, EFFR, Brent, US CPI NSA, reserves, GS2), JK shocks; user files: BI JISDOR export 2013-05-20 to 2023-12-29 and the 2024-2026 reconstruction with its independent checks
- Outputs: ecb_daily 2004-01-02..2026-12-08 (5875); JISDOR 2013-05-20..2026-11-27 (3276), 70/70 independent checks, no weekend dates; BIS daily rates equal ECB crosses to 1e-6 (2014-2026); 42 days with |JISDOR-ECB| > 2%, 37 of them Aug-Nov 2013, the rest 2014-12-15, 2015-10-07 and Mar-Apr 2020
- Decision: Stage user files in data/staging/idr/fc (gitignored); public series downloaded (source: user; confirmed by user). Rationale: User approved design A including data staging.
- Flag: JK shocks end 2026-09-16: later FOMC meetings count as zero surprise in fed_reg (affects the last ~3 months)

### pre_registration (iteration 1, 2026-12-13T08:09:37Z)

- Inputs: SHA-256 before the first evaluation run: config.yaml: c06e33faedaf6e67beffabf3a9152692f037c2ccfb7e79bb732ede3d5baffc9e;common.py: 20f3999ac4df08ec71467beffc26256c6bbb5b7ce2d1b78d8d9c7702c44162cc;block_a_point.py: b668e6a52d8ff934b6216f02f2813b32cc94e51010e8024c92f2b0716114fccb;fetch_data.py: 57183990c85138ac1f94f6c09d2fac8d9e1705221a6b57bd9ba79c4a890017ae
- Outputs: No forecast had been scored when these hashes were taken

### estimation (iteration 1, 2026-12-13T08:23:00Z)

- Inputs: Block A (block_a_point.py, hashed at pre-registration): 13 point models on two clocks, h = 1, 5, 20, 60, 120, 250
- Outputs: ECB clock 4,848 origins (2008-01-02..2026-12-08), JISDOR 2,779 (2015-06-01..2026-11-27). Look-ahead check: forecasts identical when later rows are removed (max diff 0.0 at 4 origins per clock). No challenger beats the random walk under the headline rule on either clock. Lowest relative MAE at 250 days: ECB uip 0.947, fed_reg 0.971; JISDOR combination 0.851 (Holm p 0.18, Clark-West p < 0.001)
- Flag: Headline null: no mechanism beats the random walk after Holm adjustment
- Code: scripts/applications/idr_usd_forecast_realtime/block_a_point.py

### estimation (iteration 1, 2026-12-13T08:23:00Z)

- Inputs: Block B (block_b_density.py, sha256 69110fff17f1e3d43fae152dfa52f29572cc2bc813afddbc1f3f2e2278ad7107): five band methods from the pre-registered config around rw and combination; 199-quantile grid, CRPS, coverage, PIT tests on non-overlapping origins
- Outputs: emp_ewma (250 most recent standardised errors) undercovers at long horizons on both clocks: ECB 95% coverage 0.89/0.78/0.65/0.54 at h = 20/60/120/250, relative CRPS 1.23-1.57; emp_long, garch_t and drift_unc stay close to nominal
- Decision: Block B written after the pre-registration hash; it implements only methods, levels and constants already fixed in config.yaml; quantile_rows later gained an optional keep argument (returns quantile vectors for block E) that does not change any score (source: parametric; not separately confirmed). Rationale: Transparency about code written after the hash.
- Code: scripts/applications/idr_usd_forecast_realtime/block_b_density.py

### estimation (iteration 1, 2026-12-13T08:23:00Z)

- Inputs: Block C (block_c_clocks.py, sha256 bf0eb859391ebf5e34a3f270a661749c00735ab0dbbbe6285186d3add3ed1d3f): JISDOR 2013-05-20..2026-11-27 against same-date ECB-time fixings
- Outputs: 3,237 JISDOR-ECB pairs. Outside 2013 the ECB-time gap carries about half the daily JISDOR variance (share 0.62 in 2014-2018, 0.53 under DNDF) and passes into the next fixing at 0.90 (se 0.06, 2014-2018) and 0.80 (0.07, DNDF), reaching about 1.0-1.2 within 3-5 fixings; no ECB reversal. Taper 2013: next-fixing pass-through 0.13 (0.03). 08:30 WIB nowcast beats the random walk every year 2015-2026 (relative MAE 0.62-0.86). FOMC: 1 s.d. JK policy shock moves the first fixing after the announcement by 0.20% on JISDOR and 0.34% on the ECB clock; the difference closes by the next fixing
- Decision: Nowcast evaluation starts at the JISDOR first origin of block A (2015-06-01) (source: parametric; not separately confirmed). Rationale: The config fixed the window (500) and minimum training (250) but not the first scored date; using block A's first origin keeps the samples comparable. Alternatives: ['start once 250 training days exist (mid-2014)'].
- Decision: Asymmetric pass-through (separate slopes for positive and negative gaps) reported as exploratory (source: parametric; not separately confirmed). Rationale: Not in the pre-registered config; labelled exploratory.
- Flag: The 2013 taper months dominate full-sample variance and pass-through statistics; results are read by pre-registered subperiod
- Code: scripts/applications/idr_usd_forecast_realtime/block_c_clocks.py

### estimation (iteration 1, 2026-12-13T08:23:00Z)

- Inputs: Block D (block_d_bvar.py, sha256 a52576bd4871ff8f40eaea426deacc14758491356afc4369975dd289cacac787): monthly Minnesota BVAR (lib.fit_minnesota_bvar, lambda 0.2, 6 lags, RW prior means, lib default sum-of-coefficients and initial-observation dummies), expanding from 2005-07, 203 origins 2010-01..2026-11; ragged edge by lib.conditional_forecast on the month-m market variables
- Outputs: BVAR relative MAE vs the monthly random walk 1.054/1.043/1.029/1.015/1.143 at 1/3/6/12/24 months (no DM rejection). Without the ragged-edge conditioning 1.61 at one month. Max companion modulus 0.9997-1.0003 (20 of 203 fits marginally above 1). Exploratory: the last fixing of month m beats the month-m average as a random-walk forecast of the monthly average (relative MAE 0.71 at one month, 0.91-0.98 at 3-24 months)
- Decision: Transformations: 100 x log for idr, cpi, reserves, vix and dxy; levels for bi_rate and us2y (source: parametric; not separately confirmed). Rationale: Not stated in config; fixed before block D ran; standard for a levels BVAR with a random-walk prior. Alternatives: ['VIX in levels'].
- Decision: When a macro release lags beyond the availability rule (reserves at the last origins), fit on the last complete row and condition on every released value up to the origin (source: data-driven; not separately confirmed). Rationale: Reserves end 2026-09; affects only the last origin, whose targets are not yet observed.
- Decision: Diagnostic variants bvar7_uncond and bvar5_market written with block D; rw_eom (end-of-month fixing as the forecast of the monthly average) added after the first block D results (source: parametric; not separately confirmed). Rationale: Time averaging makes the month-m average a stale random-walk forecast (Working 1960); reported as post hoc and exploratory.
- Flag: rw_eom is post hoc: it is not a test of the pre-registered hypotheses
- Code: scripts/applications/idr_usd_forecast_realtime/block_d_bvar.py

### estimation (iteration 1, 2026-12-13T08:23:00Z)

- Inputs: Block E (block_e_register.py, sha256 5a86d5da8371e517cf8db462f2993100ec81955d5ce6515d4927fb066d740b06)
- Outputs: register/register_2026-12-13.csv (sha256 a665a55f2980f39041393fdb8db83ba03183e46838a773fe70dcad7ca37b6f8d), created 2026-12-13T08:20:45Z; official point = random walk (ECB origin 2026-12-08 at 18,398.5; JISDOR origin 2026-11-27 at 18,375); bands by the lowest-CRPS rule; challengers as shadow forecasts
- Decision: Horizons whose indicative target date is on or before the registration date are kept but marked registered = False (ECB h = 1; JISDOR h = 1, 5) (source: parametric; not separately confirmed). Rationale: Staged data end before the registration date; those outcomes may already be public. Alternatives: ["refresh the data first (would change every block's sample)"].
- Code: scripts/applications/idr_usd_forecast_realtime/block_e_register.py

### sensibility (iteration 1, 2026-12-13T08:23:00Z)

- Inputs: Blocks A-E outputs
- Outputs: Signs and magnitudes checked against theory and the earlier companion studies
- Decision: No result re-specified after the checks; all flags reported in the paper (source: parametric; not separately confirmed). Rationale: Pre-registered design.
- Flag: PPP pull is 1.65-1.67 x the random-walk MAE at 250 days in 2022-2026: an anchor-based closure pulls toward appreciation while the rupiah trended weaker, the same appreciation bias found in the simulator that motivated the study
- Flag: UIP's small long-horizon gain (0.947) comes from calm, trendless periods (0.87-0.88) and reverses in stress and trend (1.18-1.21): it works as a drift proxy, not as a reliable mechanism
- Flag: Band undercoverage of the short-memory empirical method (emp_ewma) at 120-250 days: trend episodes are under-represented in a 250-error window
- Flag: Taper 2013: JISDOR passed only 0.13 of the ECB-time gap into the next fixing, consistent with onshore smoothing; read separately
- Flag: FOMC: hawkish JK policy shock depreciates the rupiah on both clocks (correct sign); the central-bank information shock is small and insignificant
- Flag: BVAR companion modulus up to 1.0003: near-unit roots expected in a levels VAR with a random-walk prior; forecasts do not explode over 25 months
- Flag: Monthly BVAR does not beat the random walk; it loses most at 24 months (1.14) and in 2010-2012 and 2022-2023

### results (iteration 1, 2026-12-13T08:37:24Z)

- Inputs: Blocks A-D rerun end to end by replicate.py; paper/make_figures.py
- Outputs: Working paper paper/paper.pdf (22 pages): 8 tables, 7 figures, 887 number macros generated from outputs/ and register/. The end-to-end rerun reproduced numbers.tex byte for byte
- Decision: Cite only the public data sources (Bank Indonesia JISDOR, ECB reference-rate framework, BIS, FRED, the Jarocinski-Karadi update) and the published literature; the two uploaded notes are not cited (source: user; confirmed by user). Rationale: User instruction 2026-12-13.
- Decision: State the April 2026 JISDOR window change without a regulation number; JISDOR availability treated conservatively as 16:30 WIB (15:30 from April 2026) (source: parametric; not separately confirmed). Rationale: bi.go.id unreachable from the session; no FOMC release since 2013 falls between 09:00 and 17:00 WIB, so event windows do not depend on the exact JISDOR time.
- Decision: block_e_register.py --score prints a message when no registered target is observed yet (edited after the register was written; the write path is unchanged) (source: parametric; not separately confirmed). Rationale: Usability.
- Flag: The register's JISDOR one-year band (empirical, all errors) is not centred on the random-walk point: its median is 18,831 because past one-year errors were mostly depreciations; reported in the paper
- Code: scripts/applications/idr_usd_forecast_realtime/paper/make_figures.py

### disposition (iteration 1, 2026-12-13T08:46:13Z)

- Inputs: Stage 7 proposal: keep as an application with no dictionary entry and re-score the register as new fixings arrive; user reply 'yes, and open a PR'
- Outputs: Run closed; session records in session_log/; PR opened from claude/busy-galileo-kxkwwg to main
- Decision: Disposition: save as application at scripts/applications/idr_usd_forecast_realtime/ with README, register/ and committed session records; no model-dictionary entry (source: user; confirmed by user). Rationale: Mode C forecast-evaluation design with no source paper to canonicalise; rerunnable in about 2.5 minutes; the register is meant to be scored as fixings arrive. Alternatives: ['archive only', 'continue iterating (refresh data and re-register)', 'discard', 'promote to canonical (no source paper)'].
- Decision: Open a pull request from claude/busy-galileo-kxkwwg to main (source: user; confirmed by user). Rationale: User request.
- Flag: Session records contain no personal data beyond the paper's author line and no values of the internal pre-2014 CDS series (not used in this study)
- Flag: Open item for the user: confirm the Bank Indonesia regulation for the April 2026 JISDOR window change

### tool_review (iteration 1, 2026-12-13T08:46:13Z)

- Inputs: Helpers in common.py, block_a..e, fetch_data.py, replicate.py
- Outputs: 4 new candidates flagged to skills/research-log/tools_to_promote.yaml (gitignored) and a third appearance added to the queued BIS fetch candidate; no lib change
- Decision: Flag forecast_comparison_tests (Clark-West, Holm, Giacomini-White, model confidence set), quantile_density_scores (quantile-grid CRPS/PIT, Berkowitz), garch_t (GARCH(1,1)-t fit and h-step variance) and asof_release_merge (release-time stamping); add fetch_data.py as a third caller of fetch_raw (BIS SDMX); keep the rest ad hoc (model definitions, JISDOR staging, xlsx reader, register) (source: parametric; not separately confirmed). Rationale: Generic and absent from lib; promotion needs an explicit developer session; lib.fit_minnesota_bvar and lib.conditional_forecast covered block D without changes. Alternatives: ['promote now (not in a user session)'].

## Disposition

- save_as_application (2026-12-13T08:46:13Z): Mode C forecast-evaluation design; pre-registered; registered forecasts to be scored as fixings arrive
