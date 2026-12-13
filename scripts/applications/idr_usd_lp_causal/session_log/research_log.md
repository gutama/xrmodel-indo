# Research log: USD/IDR local projections and causal inference

## Versions

- **v1** (2026-12-10T09:15:00Z): superseded (design blocks A-E)
- **v2** (2026-12-10T12:10:00Z): superseded (Stage 5 remedies: BI rule v2, DNDF window to 2020-01, log-vol robustness); parent v1
- **v3** (2026-12-10T15:00:00Z): superseded (first circulated draft, PR #2 before review); US CPI 2025-10 interpolated; all blocks re-run; paper written
- **v4** (2026-12-13T07:38:28Z): current; revision after PR review (event windows from fixing times, horizon-matched LP-IV first stage, joint shock histories, observed-quartile reserve cover, appendices, new title)

## Decisions by stage

### knowledge_base_init (iteration 1, 2026-12-10T09:05:00Z)

- Inputs: Existing Indonesia KB (economy-profile.md, policy-regime.md, data-sources.md) from the companion BVAR run, user-verified there
- Outputs: KB reused as is; DNDF launch date (Nov 2018) and foreign SBN ownership figures taken from it
- Decision: Reuse the existing Indonesia knowledge base (source: knowledge_base; confirmed by user). Rationale: Same economy and question; KB verified in the companion run. Alternatives: Rebuild KB.

### intake_triage (iteration 1, 2026-12-10T09:10:00Z)

- Inputs: User: 'we are to going to make a new paper with the same spirit but using local projection and causal inference methods'
- Outputs: Mode C (open question, named method families); anchored on dictionary entries jorda_2005_lp, stock_watson_2018_lpiv, auerbach_gorodnichenko_2012, romer_romer_2004_narrative_mp
- Decision: Mode C with LP and causal-inference designs (source: user; confirmed by user). Rationale: Open research question (drivers of USD/IDR and policy control) with named methods, not a paper to replicate. Alternatives: Mode A on stock_watson_2018_lpiv (US-only spec, does not answer the question).

### model_selection (iteration 1, 2026-12-10T09:15:00Z)

- Inputs: Proposal of blocks A-E (+ optional F); user reply 'yes to all, go ahead and download'
- Outputs: Design: A LP-IV / LP on JK Fed MP and CBI shocks; B daily FOMC event study; C state-dependent LP; D LP on a Romer-Romer-style BI rule residual; E DNDF (Nov 2018) synthetic control on realised volatility with a DiD event study as cross-check; F (McKay-Wolf counterfactual) deferred
- Decision: Blocks A-E, F decided after A and D (source: user; confirmed by user). Rationale: Re-test the companion paper's four findings with external-instrument, high-frequency, state-dependent and natural-experiment identification. Alternatives: Proxy SVAR (lib proxy_svar_irf); Bayesian LP only.
- Decision: Monthly 2006M1-2026M9 plus daily FOMC event study (source: user; confirmed by user). Rationale: JK shocks are monthly/FOMC-level; ~250 months; daily FX from BIS for IDR and 19 peers. Alternatives: Quarterly (too few obs for LP-IV).
- Decision: CDS: public BI monthly series from 2014 only; internal pre-2014 series not used (source: user; confirmed by user). Rationale: Keeps the public repository free of internal data; monthly frequency needed anyway. Alternatives: Splice the internal quarterly series (not monthly; not public).
- Decision: Jarocinski-Karadi (2020) MP/CBI shocks as main Fed instrument, Bauer-Swanson (2023) MPS_ORTH as robustness (source: parametric; confirmed by user). Rationale: JK separate policy from information effects, matching the companion paper's Fed-tightening vs news distinction; BS end 2023-12. Alternatives: Gertler-Karadi FF4 surprises; Nakamura-Steinsson.
- Flag: lib has no Anderson-Rubin sets, synthetic control or event-study tools: written as application code under scripts/applications/idr_usd_lp_causal/ (no lib edits)
- Flag: Monthly portfolio-flow data unreachable (DJPPR, BI blocked; IMF investor-base dataset link not found): state-dependence uses reserve cover and a foreign-ownership era split

### data_retrieval (iteration 1, 2026-12-10T09:40:00Z)

- Inputs: User approved downloads into data/staging/idr (gitignored)
- Outputs: data/staging/idr/lp/: monthly_panel.csv (2004M1-2026M11; JK shocks 1990M2-2026M9 complete; BS 1988M2-2023M12; CDS 2014M1-2026M5), fx_daily.csv (20 currencies, 2004-01-01 to 2026-12-08), fomc_events.csv (334 announcements to 2026-09-16), raw files
- Decision: Raw downloads in data/staging/idr/lp/, built by scripts/applications/idr_usd_lp_causal/fetch_data.py (source: user; confirmed by user). Rationale: Reproducible recipe; nothing distributed. Alternatives: lib.fetch_data cache under data/<id>/ (shared jk_shocks cache points at the frozen 2024 JK file).
- Flag: COP daily series includes calendar days (weekend carry-forward): realised volatility must use weekdays only
- Flag: TRY 2021-12-21 daily move 31% and RUB 2014/2022 episodes: candidates for donor-pool exclusion
- Flag: JK fomc_surprises_jk.csv is not in the updated repo (not needed)
- Code: scripts/applications/idr_usd_lp_causal/fetch_data.py

### specification (iteration 1, 2026-12-10T10:20:00Z)

- Inputs: Stage 2 proposal (common LP settings, blocks A-E details, first-stage F table); user reply 'yes to all, go ahead'
- Outputs: config.yaml for scripts/applications/idr_usd_lp_causal/
- Decision: Block A headline = reduced-form LP on the JK MP shock (CBI in the same regression), per one s.d.; LP-IV per +25 bp US 2y with Anderson-Rubin sets second (source: user; confirmed by user). Rationale: First-stage F of JK MP_median on US 2y is 7.9 (6 lags) to 9.0 (12 lags), below 10. Alternatives: LP-IV headline with JK poor-man's MP (F 12.3) or Bauer-Swanson (F 20.6, ends 2023).
- Decision: Monthly, 6 lags baseline (12 robustness), horizons 0-24, lag-augmented LP (source: user; confirmed by user). Rationale: ~50 regressors on ~240 months; MOP (2021) inference for persistent data. Alternatives: 12 lags baseline.
- Decision: Lag-augmented LP uses Eicker-Huber-White (HC1) standard errors as MOP (2021) prescribe, not HAC; the proposal said HAC. Non-augmented Newey-West LP is reported as a robustness row (source: parametric; not separately confirmed). Rationale: Library implementation of lag augmentation; theoretically correct pairing. Alternatives: HAC with lag augmentation.
- Decision: Block C states: foreign-ownership era dummy 2010M1-2020M2 and AG logistic reserve-cover state (gamma 1.5, 12-month mean lagged, centred on median 7.3 months) (source: user; confirmed by user). Rationale: Monthly foreign SBN holdings unreachable; era dates from KB. Alternatives: VIX regime.
- Decision: Block D: BI rule residual with pre-meeting rupiah window (source: user; confirmed by user). Rationale: Removes within-month reverse causality from depreciation to hikes. Alternatives: Info set to t-1 only.
- Decision: Block D refinement: pre-meeting window ends the day before the BI decision (change months, daily BI rate) or before the year's median decision day (hold months), instead of a fixed 15th (source: data_driven; not separately confirmed). Rationale: BI decisions fell on days 1-11 of the month until 2012 and mid/late month from 2013; a fixed 15th would include post-meeting moves before 2013. Alternatives: Fixed 15th as proposed.
- Decision: Block E: DNDF synthetic control, pre 2010M1-2018M10, post 2018M11-2020M2, 16 donors (CNY, TRY, RUB excluded), placebos in space and time, DiD event study (source: user; confirmed by user). Rationale: As proposed. Alternatives: Longer post window (COVID confounds).
- Decision: Data corrections: BIS BI rate glitch 25-28 Nov 2014 set to 7.75 (month-end 2014-11 = 7.75); BI rate spliced -1.25 pp before 2016-08 (as companion study); CPI monthly seasonality removed by month dummies on dlog (source: knowledge_base; not separately confirmed). Rationale: BI hiked to 7.75 on 18 Nov 2014 and did not cut before 1 Dec; instrument switch is not a policy move; CPI is NSA. Alternatives: Step dummy for the switch.
- Flag: First-stage check during spec design also printed impact rupiah responses; not used for any choice (instrument and headline rule fixed before)
- Code: scripts/applications/idr_usd_lp_causal/config.yaml

### estimation (iteration 1, 2026-12-10T11:30:00Z)

- Inputs: config.yaml (Stage 2), staged data in data/staging/idr/lp/
- Outputs: outputs/: a_fed_lp.csv, a_fed_ar.csv, b_event_*.csv, c_state_lp.csv, c_state_diff.csv, d_bi_*.csv, e_*.csv, JSON diagnostics per block; runner replicate.py (about 14 s)
- Decision: Anderson-Rubin sets solved analytically (ratio of quadratics in the effect) with NW(h+1) HAC; validated: LP-IV point lies inside every set, sets bounded for the rupiah at all horizons (first-stage F 9.5) (source: parametric; not separately confirmed). Rationale: lib has no weak-IV-robust inference. Alternatives: Grid inversion.
- Decision: Regime-difference SEs for block C computed in app code by rebuilding the lib design; point differences asserted equal to lib output (source: parametric; not separately confirmed). Rationale: lib reports regime bands, not the difference test. Alternatives: Compare overlapping bands.
- Decision: Event study timing placebo (fixings d-1 to d, both pre-announcement) added to block B (source: parametric; not separately confirmed). Rationale: Checks that the window brackets the announcement. Alternatives: None.
- Code: scripts/applications/idr_usd_lp_causal/replicate.py

### diagnostics (iteration 1, 2026-12-10T11:35:00Z)

- Inputs: Block outputs
- Outputs: A: JK MP 1 s.d. (4.1 bp) raises US 2y 5 bp on impact; IDR +0.63% at 12m (90% excl. 0), +0.94% at 18m; LP-IV per +25 bp: IDR +2.1% at 12m, AR90 [0.15, 6.69]; BI rate +0.43 pp at 12m, AR90 [0.15, 0.96]; reserves -4.1% at 1m, AR90 [-12.9, -1.2]. CBI 1 s.d.: IDR -0.4% over 0-3m (90% band touches 0), reserves +0.64% and VIX -1.5 on impact (both 90% excl. 0). B: 179 FOMC events; MP 1 s.d. (4.9 bp) -> IDR +0.29% overnight (t 7.0), CBI +0.04 (t 0.7); placebo pre-window 0.03 (t 1.0); rupiah not different from 16 peers (interaction -0.01); same before and after Nov 2018. C: thin vs ample reserve cover: IDR impact difference +2.46 pp (t 1.9), reserves -2.25/-3.10 at 0/1m (t -2.0/-2.6); foreign-ownership era: no amplification. D: rule R2 0.52; +25 bp BI shock: IDR -0.57% impact (90% [-1.26, 0.13]) vs +0.18 without the pre-meeting window. E: synthetic control (INR .37, MYR .40, THB .18, BRL .05) gap +0.82 pp post (placebo p 0.53); pre-RMSPE 2.9 vs mean vol 6.5; DiD +2.35 (permutation p 0.94)
- Flag: A: MP shock lowers VIX at 6m (-1.47, 90% excl. 0) and raises CPI by ~0.2% from 6m before the rupiah depreciates: unexpected signs, small
- Flag: A: monthly LP impact on the rupiah is imprecise (+0.07, CI [-0.38, 0.52]) although the daily effect is precise; consistent magnitudes (daily ~0.24% per monthly s.d. lies inside the monthly CI)
- Flag: D: price puzzle - CPI +0.19% on impact and +0.33% at 1m after a +25 bp BI shock (90% excl. 0)
- Flag: D: placebo failure - BI shock predicts a fall in the US 2y yield of 0.2-0.4 pp at 6-24m (90% excl. 0) and VIX -1.4 on impact: shock correlated with the global cycle
- Flag: D: BI shock coincides with FX sales (cumulative FXI -0.75 bn on impact, -2.2 bn at 6m): rupiah response mixes the two tools
- Flag: E: pre-period fit weak (RMSPE 2.9 on mean 6.5); post window starts with the Nov 2018 rupiah rally (vol 10.9) and ends in Feb 2020, which already contains COVID turbulence (IDR vol 10.7 vs synthetic 5.1)
- Flag: C: foreign-era dummy is a time split and confounds other changes; reserve-cover state partly endogenous though lagged and smoothed

### sensibility_check (iteration 1, 2026-12-10T12:10:00Z)

- Inputs: Stage 4 flags; proposed remedies; user reply 'Yes'
- Outputs: Block D rule extended; block E window and robustness outcome changed; both re-run
- Decision: Block D baseline rule adds same-month changes in US 2y, VIX, broad USD, terms of trade and a dummy for fuel-price hike months (2008-05, 2013-06, 2014-11, 2022-09); first rule kept as variant rule_v1 (source: user; confirmed by user). Rationale: Price puzzle and US-yield placebo failure in rule_v1. Alternatives: Report rule_v1 only; drop block D.
- Decision: Block E post window ends 2020-01 (first run to 2020-02 kept as comparison); log realised volatility added as robustness outcome (source: user; confirmed by user). Rationale: Feb 2020 already shows COVID turbulence for the rupiah (vol 10.7 vs synthetic 5.1), against the intent of a pre-COVID window. Alternatives: Keep Feb 2020.
- Decision: Block A VIX and CPI oddities reported as is (source: user; confirmed by user). Rationale: Small, single-horizon, no clear mechanism. Alternatives: Drop VIX/CPI outcomes.
- Decision: Block D presented as descriptive only (source: user; confirmed by user). Rationale: Pre-agreed rule: placebo still fails after the remedy (US 2y -0.28 to -0.44 pp at 6-24m, 90% excl. 0); price puzzle smaller but present (CPI +0.13/+0.18% at 0/1m). Alternatives: Present as causal with caveat.
- Flag: Remedies chosen after seeing first-run results (anomaly-driven, documented)
- Flag: Block E after remedy: SC gap +0.50 pp (placebo p 0.71; one-sided p for a reduction 0.65); log vol gap +0.10 (p 0.82); DiD +2.05 (perm p 0.88): no evidence DNDF lowered spot volatility
- Flag: Block D after remedy: fuel dummy t 8.2; IDR -0.47% on impact per +25 bp (90% [-1.18, 0.24])
- Code: scripts/applications/idr_usd_lp_causal/block_d_bi.py; block_e_dndf.py

### final_results (iteration 1, 2026-12-10T11:01:05Z)

- Inputs: Stage 5 remedies re-run (v2); user reply 'Yes' to move on to the paper
- Outputs: paper/paper.tex, paper/paper.pdf (23 pages), paper/references.bib, paper/figures/fig1-7, paper/tables/tab_event, tab_lpiv, tab_state, tab_bi, tab_dndf, tab_robust, paper/numbers.tex (all numbers generated from outputs/ by paper/make_figures.py)
- Decision: US CPI for 2025-10 (not published by BLS) filled log-linearly from Sep and Nov 2025 via config data.corrections.interpolate_monthly; all blocks re-run (source: data_driven; not separately confirmed). Rationale: The gap made every monthly LP drop 2025-10 and treat 2025-11's lag as 2025-09. Found while writing the paper. Effect: first-stage F 9.5 -> 10.1, IDR at 18m 0.94 -> 1.00, no conclusion changed; disclosed in the paper's Appendix A. Alternatives: Drop US CPI from the controls; end the sample in 2025-09.
- Decision: Event-window description corrected: the BIS daily IDR series is a computed rate ('average of observations', six decimals; likely an ECB-based cross rate), not BI's Jakarta fixing. Window [d, d+1] and placebo [d-1, d] unchanged; docstrings, config comments and paper text corrected (source: data_driven; not separately confirmed). Rationale: Any daily rate dated d is recorded before a 2 p.m. ET announcement on d; the pre-window placebo (0.04, t 1.0) supports the timing. Alternatives: Intraday or JISDOR data (not available publicly for the full sample).
- Decision: Paper headline ordering: event study first, monthly LP second, LP-IV with AR sets third; block D reported as descriptive; DNDF reported as a low-power null (source: user; confirmed by user). Rationale: Follows the Stage 2 headline rule and the pre-agreed placebo criterion for block D. Alternatives: LP-IV headline.
- Flag: Monthly IDR path (delayed depreciation at 12-18m) is not robust to Bauer-Swanson shocks or Bayesian LP shrinkage; stated in the paper
- Flag: Monthly MP shock raises CPI and lowers VIX at 6m: residual information content at monthly frequency; stated in the paper
- Flag: Block D fails the US-yield placebo after the remedy: descriptive only
- Code: scripts/applications/idr_usd_lp_causal/paper/make_figures.py

### disposition (iteration 1, 2026-12-11T02:58:26Z)

- Inputs: Stage 7 proposal: save as application in the existing folder, add README.md, commit the session records to session_log/, close the run; user reply 'yes, and open a PR'
- Outputs: README.md added; session_research_log.json, research_log.md and run_state.json copied to session_log/; run closed; PR opened against main
- Decision: Disposition: save as application at scripts/applications/idr_usd_lp_causal/, with README and committed session records (source: user; confirmed by user). Rationale: Mode C research design with five identification strategies; results checked against economic sensibility with documented remedies; rerunnable in about 15 seconds when new data arrive. Alternatives: ['archive only', 'continue iterating (block F, McKay-Wolf counterfactual)', 'discard', 'promote to canonical (no source paper)'].
- Decision: Open a pull request from claude/busy-galileo-kxkwwg to main (source: user; confirmed by user). Rationale: User request.
- Flag: Session records contain no personal data and no values of the internal pre-2014 CDS series
- Flag: Block F (McKay-Wolf counterfactual) remains deferred

### tool_review (iteration 1, 2026-12-11T02:58:26Z)

- Inputs: Helper functions in common.py, block_a..e, fetch_data.py, replicate.py
- Outputs: 3 new candidates flagged to skills/research-log/tools_to_promote.yaml (gitignored) and a second appearance added to the queued BIS/IMF fetch candidate; rest kept ad hoc; no lib change
- Decision: Flag anderson_rubin_sets (lib/lp.py), regime_difference (option on lib state_dependent_lp_irf) and the synthetic-control helpers sc_weights/synth/placebos (new lib/synthetic_control.py); record the BIS/IMF fetch branches as a second caller of the queued fetch_raw candidate (consolidation: promote in a developer session); keep the rest ad hoc (data loaders, event windows, BI rule, xlsx reader) (source: parametric; not separately confirmed). Rationale: Orchestrator tool-review signals: generic and absent from lib; promotion needs an explicit developer session. Flags touch only the gitignored queue and are reported to the user. Alternatives: ['promote now', 'keep all ad hoc'].

### revision_v4_event_study (iteration 4, 2026-12-13T07:38:28Z)

- Inputs: PR review on gutama/xrmodel-indo#2 (2026-12-11, point 1); BIS XRU documentation (ECB reference rates, 13:15 GMT); ECB framework for euro reference rates (23 June 2026); JK release times; Bauer-Swanson event sheet FOMC (update 2023)
- Outputs: block_b_event.py rewritten; fixing-to-fixing MP 0.29 (0.04), n 179; restricted 0.29 (n 165); placebo 0.04 (t 1.2); common 143 dates: JK 0.29 (0.05), BS orth 0.20 (0.06), BS unadjusted 0.26 (0.04); post-minus-pre -0.03 (90% -0.21 to 0.14); ECB panel 13 ccys IDR x MP -0.05 (0.05), rank 9
- Decision: Build event windows from release time (JK datetime, America/New_York) and the ECB fixing at 14:15 Europe/Berlin: pre = last fixing at or before the release, post = next fixing, placebo = the two fixings before pre; two-fixing window as robustness (source: user; confirmed by user). Rationale: The BIS daily rupiah is the ECB reference rate set in Frankfurt; date-based windows misplace weekend and early releases (e.g. Sunday 9 May 2010). Identical windows with a 14:10 fixing; 9 releases have pre on an earlier date; 4 fall within 15 minutes of a fixing. Alternatives: ['keep date-based d to d+1 windows'].
- Decision: Restricted sample: release on the same Frankfurt date as pre, at or after 14:30, pre and post on consecutive business days; windows spanning more than 5 days dropped (source: user; confirmed by user). Rationale: Removes releases close to the fixing and windows spanning holidays. n = 165 against the reviewer's 162 (164 if the placebo window must also be consecutive); coefficient 0.29 in both.
- Decision: Same-sample Bauer-Swanson comparison on the 143 announcements both series cover (to Dec 2023), each shock scaled by its sd on those dates (source: user; confirmed by user). Rationale: Like-for-like comparison. BS orth 0.20 vs reviewer 0.16: scaling differs (common-sample sd 4.55 bp; full-sample sd 5.37 gives 0.23). Alternatives: ['full-sample sd'].
- Decision: Test the change after November 2018 by interacting both shocks with a post dummy; describe the information shock as imprecise (source: user; confirmed by user). Rationale: Direct test instead of comparing split-sample coefficients. Difference -0.03 (se 0.11) vs the reviewer's +0.01; both intervals span zero.
- Decision: Peer panel restricted to the 13 ECB-sourced currencies with identical windows; 17-currency two-day panel kept as a second panel (source: parametric; not separately confirmed). Rationale: TWD, CLP, COP, PEN and (since 2022) RUB are not ECB-fixed, so fixing windows would not line up. Alternatives: ['one 17-currency panel with mixed windows'].
- Flag: Reviewer numbers reproduced up to sample definition and scaling; differences reported in the PR reply
- Code: scripts/applications/idr_usd_lp_causal/block_b_event.py

### revision_v4_monthly (iteration 4, 2026-12-13T07:38:28Z)

- Inputs: PR review points 2 and 3
- Outputs: common.shock_history; block_a_fed.py: lags of both shocks in every equation; LP-IV point estimate, delta-method se and AR set from one horizon-specific first stage; tab_firststage.tex; one-month rupiah 0.26 (was 0.33); LP-IV IDR 12m 2.60 [0.44, 7.66], BI 12m 0.40 [0.07, 0.99]; first-stage F 9.2-12.9
- Decision: Use one horizon-specific first stage (same sample as the reduced form) for the LP-IV point estimate, the delta-method band and the Anderson-Rubin set; report the first-stage coefficient, F and n by horizon (source: user; confirmed by user). Rationale: The first draft divided by a single full-sample first stage; with its controls the reviewer's numbers are reproduced exactly (12m rupiah 2.02 -> 1.99, BI 0.41 -> 0.40).
- Decision: Correct the first-draft first-stage F: 10.1 reported without the small-sample factor; with it, F at horizon 0 was 8.0 (source: data-driven; not separately confirmed). Rationale: Found while aligning the first stages; documented in Appendix A item 7(b).
- Decision: Include lags of both shocks (from the full shock series from 2004) in every monthly equation: lag augmentation p+1 in the baseline, p lags in the non-augmented, LP-IV and state designs (source: user; confirmed by user). Rationale: Equation (2) promised both shocks' lags while lib lp_irf only adds the estimated shock's own lags; one-month rupiah response 0.33 -> 0.26 as the reviewer found.
- Decision: Phrase scaled results as responses to a Fed shock scaled by its two-year-yield response; keep the delayed depreciation secondary (source: user; confirmed by user). Rationale: Exclusion restriction for US yields is not credible.
- Code: scripts/applications/idr_usd_lp_causal/block_a_fed.py; common.py

### revision_v4_state_and_appendix (iteration 4, 2026-12-13T07:38:28Z)

- Inputs: PR review points 4 and 5
- Outputs: block_c_state.py: observed-quartile comparison (p25 6.83, p75 8.41 months; weights 0.63 and 0.19), crisis exclusions; block_e_dndf.py: version without Nov 2018 (gap 0.19, p 0.47); paper retitled and restructured (BI rule and DNDF in Appendices B and C)
- Decision: Report the reserve-cover comparison at the observed 25th and 75th percentiles of the smoothed cover, with sensitivity to dropping shock months inside the GFC, COVID, both, and all four shaded episodes (source: user; confirmed by user). Rationale: The first draft's 2.51 pp compared the ends of the logistic weight; at the observed quartiles it is 1.28 (t 2.3) with joint shock histories (1.10 with the old controls).
- Decision: State that the reserve-cover difference rests on the onset of COVID-19 (excl GFC+COVID 0.39, t 1.1; excl COVID alone 0.09; excl GFC alone 1.69), correcting an initial draft sentence that attributed it to the GFC (source: data-driven; not separately confirmed). Rationale: Single-episode exclusions: in March 2020 cover was ample and a large easing shock coincided with a sharp depreciation.
- Decision: Report state-dependent responses only to 6 months (source: parametric; not separately confirmed). Rationale: 126 regressors on 243 months; estimates unstable beyond 6 months. Alternatives: ['report to 24 months'].
- Decision: Describe the monthly sequence as reserves falling early and the rate rising later; do not attribute the reserve fall to dollar sales (source: user; confirmed by user). Rationale: Intervention proxy one-month response -0.19 bn (90% -0.70 to 0.32); reserves are in dollars and include valuation effects.
- Decision: Move BI rule and DNDF exercises to appendices; add a DNDF version without November 2018; remove the claim that the design rules out a large immediate volatility reduction; retitle to 'Fed Policy Surprises and the Rupiah: Announcement-Day Evidence and Monthly Responses' and frame against Hoek, Kamin and Yoldas (2022) (source: user; confirmed by user). Rationale: Reviewer point 5.
- Flag: Choices in review items revised after seeing results; Appendix A notes that their intervals lack nominal coverage
- Code: scripts/applications/idr_usd_lp_causal/block_c_state.py; block_e_dndf.py; paper/

## Disposition

- save_as_application (2026-12-11T09:00:00Z): Mode C research design; five identification strategies; sensibility checks with documented remedies; block D descriptive only
- save_as_application (2026-12-13T07:38:28Z): Revision v4 after review; same destination, records updated in session_log/
