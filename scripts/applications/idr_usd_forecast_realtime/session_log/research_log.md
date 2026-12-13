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

