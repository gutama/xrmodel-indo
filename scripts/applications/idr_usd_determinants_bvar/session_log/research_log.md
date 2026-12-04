# Research log: USD/IDR determinants BVAR

## Versions

- **v1** (2026-12-04T09:35:36Z): comparison (11 variables, no CDS)
- **v2** (2026-12-04T10:00:00Z): current (headline, 12 variables with CDS); adds sovereign CDS; lambda_1=0.26

## Decisions by stage

### knowledge_base_init (iteration 1, 2026-12-04T09:35:36Z)

- Inputs: skills/knowledge-base/context/ empty; repo id xrmodel-indo implies recurring Indonesia work
- Outputs: Drafted economy-profile.md, policy-regime.md, data-sources.md (status DRAFT, awaiting user verification)
- Decision: Set up an Indonesia knowledge base rather than the one-off parametric fast path (source: parametric; not separately confirmed). Rationale: Recurring Indonesia work expected; agent proposed, user did not object and requested the empirical run
- Flag: KB content is parametric until the user verifies the items marked (verify)

### intake_triage (iteration 1, 2026-12-04T09:35:36Z)

- Inputs: User: 'what determines usd/idr exchange rate in Indonesia, and how to control it'; follow-up: 'empirical analysis, add financial account (bond and equity flows) in determinants'
- Outputs: Mode C (research design); no dictionary entry for Indonesia/exchange-rate determinants
- Decision: Mode C (source: dictionary; confirmed by user). Rationale: Open research question, no named paper or method

### model_selection (iteration 1, 2026-12-04T09:35:36Z)

- Inputs: Candidates proposed in turn 1: (1) small-open-economy BVAR with block exogeneity + sign restrictions; (2) proxy SVAR / LP-IV with US MP surprises
- Outputs: Option 1 confirmed; user added portfolio bond and equity flows (financial account) to the determinants
- Decision: Small-open-economy Minnesota BVAR, foreign block exogenous, sign (+zero) restrictions; FEVD + historical decomposition for 'determinants', BI-rate shock IRFs + scenarios for 'control' (source: user; confirmed by user). Rationale: Answers both questions in one system; block exogeneity is required for a small open economy
- Decision: Add portfolio debt and equity inflows (BOP financial account) as endogenous variables (source: user; confirmed by user). Rationale: User request
- Flag: Monthly flow proxies (DJPPR SBN ownership, IDX foreign net buy) unreachable from sandbox; official flows are quarterly -> frequency decision deferred to Stage 2
- Flag: lib MF-VAR supports only growth-rate (Mariano-Murasawa) aggregation, not flow sums -> not usable for quarterly flows without dev work

### specification (iteration 1, 2026-12-04T09:47:38Z)

- Inputs: Stage 2 proposal (quarterly SOE BVAR, 11 variables, zero+sign identification); user reply: 1 quarterly, 2 add sovereign CDS as domestic variable, 3 identification ok, 4 KB drafts suffice
- Outputs: Confirmed spec v1: quarterly 2006Q1-2026Q2; 12 variables (foreign: us2y, usd_broad, vix, ctot; domestic: rgdp, cpi, bi_rate(spliced), bond flows %GDP, equity flows %GDP, cds_5y, idr_usd, reserves); Minnesota BVAR p=2 (IC check to 4), config priors, block exogeneity; zero(foreign)+sign identification per proposal table
- Decision: Quarterly frequency, 2006Q1-2026Q2 (source: user; confirmed by user). Rationale: Official BOP flows and real GDP quarterly; USD broad index starts 2006-01; GDP/CTOT end 2026Q2
- Decision: Add Indonesia 5Y sovereign CDS spread (domestic block) (source: user; confirmed by user). Rationale: User request; sovereign risk premium channel
- Decision: CDS left unrestricted in all identified shocks (source: parametric; not separately confirmed). Rationale: Keeps the user-approved identification unchanged after the variable addition; data decide how CDS responds
- Decision: Identification: foreign block recursive (us2y, vix, usd_broad, ctot), domestic shocks zero impact on foreign vars; BI tightening (+rate, -GDP, -CPI; IDR free), portfolio outflow (-bond, -equity, +IDR/USD), demand (+GDP,+CPI,+rate), supply (+GDP,-CPI), FX sales indicative (-reserves, -IDR/USD); horizons 0-1 (source: user; confirmed by user). Rationale: Agnostic on the rupiah response to BI tightening
- Decision: KB drafts accepted as sufficient (source: user; confirmed by user). Rationale: User reply 'suffice'
- Flag: CDS: Bank Indonesia's official 5Y CDS series starts 2014-01; no reputable free source back to 2006 (Kaggle candidate is model-generated; worldgovernmentbonds would need scraping an undocumented endpoint) -> user decision pending
- Flag: Sample feasibility with CDS: 12 vars x 2 lags + c = 25 coef/eq vs T_eff=80 (3.2x)

### data_retrieval (iteration 1, 2026-12-04T09:47:38Z)

- Inputs: fetch_data.py: BIS SDMX v2, IMF portal SDMX 2.1, FRED public CSV
- Outputs: 13 raw series staged at data/staging/idr/raw_*.csv; quarterly panel data/staging/idr/quarterly_panel.csv; all 11 non-CDS model variables complete 2006Q1-2026Q2
- Decision: Quarterly aggregation: averages of complete quarters for monthly/daily series; quarterly series as published (source: parametric; not separately confirmed). Rationale: Standard; avoids partial-quarter averages
- Flag: Bug caught and fixed before use: daily VIX partial 2026Q4 passed a 40-day threshold; rule now requires >=50 days and an observation in the quarter's last month
- Flag: NGDPSAXDCIDQ is in millions of IDR (scaling for flows % GDP)
- Flag: Cache registration (lib.fetch_data csv_file -> data/idr_quarterly/) pending: lib deps (scipy, statsmodels, plotly) not installed; numpy 2.5 present vs framework pin <2

### data_disposition (iteration 1, 2026-12-04T09:47:38Z)

- Inputs: First write of Indonesia data to disk
- Outputs: Staging written; cache pending
- Decision: Data: cache at data/idr_quarterly/ (option 2); raw bytes kept in data/staging/idr/ (gitignored). Fetcher: ad-hoc recipe in scripts/applications/idr_usd_determinants_bvar/fetch_data.py (option 1) (source: user; confirmed by user). Rationale: Proposed to and confirmed by user; connector/lib-fetcher promotion deferred to Stage 7

### revision (iteration 1, 2026-12-04T09:53:33Z)

- Inputs: User: approve dependency install; CDS option B
- Outputs: Spec v1 = 11 variables without CDS (preliminary); v2 with CDS pending a user-supplied 2006-2026 CDS file
- Decision: Run v1 without CDS now; CDS model becomes the headline v2 when data arrive; both reported (source: user; confirmed by user). Rationale: No reputable free CDS before 2014; user chose option B
- Decision: Python 3.12 .venv with requirements-reproduction.txt pins (numpy 1.26.4, scipy 1.17.1, statsmodels 0.14.6, plotly 6.8.0, pandas 3.0.3) (source: user; confirmed by user). Rationale: Container Python 3.13 has numpy 2.5 (framework untested on numpy 2)

### data_retrieval (iteration 2, 2026-12-04T09:53:33Z)

- Inputs: fetch_data.py run with lib
- Outputs: Cache data/idr_quarterly/ registered in data/registry.local.yaml (13 series, 2004-03..2026-09)
- Decision: Mapping and transforms as confirmed in the Stage 2 table (logs x100; flows % of quarterly nominal GDP in USD; BI rate spliced -1.25pp pre-2016-08 pro rata by month; CPI SA by quarterly dummies on dlog) (source: user; confirmed by user). Rationale: Confirmed with the Stage 2 specification

### estimation (iteration 1, 2026-12-04T09:53:33Z)

- Inputs: config.yaml v1: lib.fit_minnesota_bvar(lags=2, MinnesotaPrior(lambda_1=0.1, lambda_2=0.5, lambda_3=1, lambda_4=100, mu=1, delta=1, lambda_bex=0.001, rw_deltas=[1,0,1,1,1,1,1,0,0,1,1]), exogenous_block=[us2y,vix,usd,ctot]) on 2006Q1-2026Q2 (T=82, T_eff=80)
- Outputs: max |eig| = 0.99999 (levels VAR with SoC prior: near unit root, expected); no IRFs computed or viewed
- Flag: lambda_2=0.5 is active because block exogeneity forces the asymmetric path

### diagnostics (iteration 1, 2026-12-04T09:53:33Z)

- Inputs: lib.diagnostics(fit, max_lag_search=4, lb_lags=8, arch_lags=4)
- Outputs: Ljung-Box(8) rejects in us2y, vix, ctot (foreign block) and bi_rate; domestic equations gdp, cpi, bond_flow, eq_flow, idr, reserves clean. JB rejects normality in most equations (2008Q4, 2020Q2 outliers). IC: AIC p=4, BIC p=1, HQ p=1.
- Decision: Class-2 automatic step: raise lag order per the specification skill's residual-autocorrelation rule (p=3,4) (source: data_driven; not separately confirmed). Rationale: Pre-specified statistical rule
- Decision: Rule did not resolve it (LB(8) p at p=4: us2y .039, vix .005, ctot .001, bi_rate .007); keep p=2 pending user decision (source: data_driven; not separately confirmed). Rationale: Lag order is not the cause
- Flag: Diagnosis (results-blind, no IRFs viewed): over-shrinkage by lambda_1=0.1. Unrestricted univariate AR(2) residuals pass LB for us2y (.16), bi_rate (.20), vix (.57); lambda_1=0.2/0.5 clears most equations.
- Flag: GLP marginal-likelihood optimum on the symmetric version of the same system: lambda_1=0.262 (log MDD -1751.35 vs -1770.29 at 0.1; +18.9). With block exogeneity at 0.262: LB(8) p us2y .024, ctot .005, bi_rate .021, all else >.10; max eig 1.0.
- Flag: Automatic-iteration budget used: 1 of 5 (lag-order rule)

### revision (iteration 2, 2026-12-04T10:00:00Z)

- Inputs: User: 'yes' to lambda_1=0.26 baseline (0.1 as sensitivity); supplied quarterly CDS 2000Q1-2013Q4 and asked to continue the series
- Outputs: lambda_1=0.26 in both configs; v2 (12 vars with CDS) is now config.yaml (headline); v1 moved to config_v1_no_cds.yaml; replicate.py gains --config/--set/--tag and writes outputs/<version>[_tag]/
- Decision: Baseline lambda_1 = 0.26 (GLP optimum 0.262 on v1); 0.1 reported as sensitivity (source: user; confirmed by user). Rationale: Results-blind: residual autocorrelation at 0.1; marginal likelihood +18.9 log points
- Decision: Same lambda_1=0.26 for v2; v2's own GLP optimum is 0.304 (log MDD -2130.38 vs -2131.60 at 0.26, a 1.2 log-point gap) (source: data_driven; not separately confirmed). Rationale: Comparability between v1 and v2; gap negligible
- Decision: CDS series: user-supplied quarterly 2000Q1-2013Q4 (source not stated) spliced at 2014Q1 with Bank Indonesia monthly 5Y CDS (2014-01..2026-05) via the CSIS Fiscal Dashboard page; quarterly averages (source: user; confirmed by user). Rationale: User asked to continue the series; BI is the official source from 2014. No overlap; continuity checked: Jan 2014 233.4 bp vs 2013Q4 236.9 bp; 2013Q4->2014Q1 change -39 bp vs q/q sd 62 bp. CSIS values match CEIC's description of the BI series (Feb 2026 83.855, Mar 2026 101.277)
- Decision: 2026Q2 CDS = average of Apr-May 2026 (June not yet published in the source) (source: parametric; not separately confirmed). Rationale: Keeps v1 and v2 on the same 2006Q1-2026Q2 sample
- Decision: CDS enters as 100*log, rw_delta=0, ordered after equity flows and before the rupiah; no sign restriction in any shock; an extra unrestricted domestic shock (other_domestic_3) (source: parametric; not separately confirmed). Rationale: Same treatment as the VIX (risk-pricing variable, skewed, mean-reverting); identification unchanged as recorded at Stage 2
- Decision: User CDS file kept in data/staging/idr/user_cds_quarterly.csv (gitignored), not committed (source: parametric; not separately confirmed). Rationale: Repository is public and the data's licence is unknown
- Flag: v2 diagnostics at lambda_1=0.26: LB(8) p us2y .024, ctot .005, bi_rate .022 (as v1); cds .41; JB rejects in most equations; max eig 1.0

### estimation (iteration 2, 2026-12-04T10:05:00Z)

- Inputs: Probe of zero+sign sampler on v2 (30,000 rotations): acceptance 0.06% (point parameters) / 0.05% (parameter draws); ~1,200 rotations/s per core
- Outputs: Runs in progress with max_rotations=400,000 will stop at ~200-250 accepted draws (target 1,000)
- Decision: Use the 400k-rotation runs as preliminary draws for the Stage 5 sensibility read; raise max_rotations to 2,000,000 for the final runs so the 1,000-draw target is met (source: data_driven; not separately confirmed). Rationale: Computational precision only (no restriction or specification change); decided from the acceptance rate before any IRF was viewed
- Flag: Parameter draws (n_param_draws=4,000) are cycled across rotation attempts, so accepted draws can share reduced-form parameters

### sensibility_check (iteration 1, 2026-12-04T10:15:00Z)

- Inputs: Preliminary draws: v2_prelim_400k (232 band draws / 333 point draws) and v1_prelim_400k (321 / 480); lambda_1=0.26, p=2
- Outputs: PASS: foreign-block exogeneity (max |response| to domestic shocks 0.002); global risk, USD and commodity-ToT shocks sensible in sign and size; portfolio outflow -> rupiah +0.7-1.0%, reserves -1.1 to -1.6%, BI rate ~0; CPI falls after BI tightening (no price puzzle); foreign/domestic FEVD split identical in v1 and v2 (foreign 49% at 1q, 44% at 20q; USD shock 27-31%). FLAGS: (1) BI tightening shock: rate +7-9 bp but GDP -0.30% and CPI -0.18% on impact, i.e. GDP -3.3 to -4.1% per 100 bp (pointwise medians), permanent; rupiah response ~0 with wide bands. (2) 'us_rate' shock (US 2y, ordered first): rupiah appreciates 0.34%, Indonesian GDP +0.3%, CDS -7% -> behaves like US growth news, not Fed tightening. (3) Foreign-shock impact bands have zero width: residual covariance not drawn under block exogeneity. (4) Split of variance among domestic shocks unstable across median-target rotations (portfolio outflow 0.3% in v1 vs 14% in v2) -> set-identified; report ranges across draws.
- Decision: Class 1 fix (presentation, not specification): report variance shares as ranges across accepted draws (captured in replicate.py) besides the median-target rotation (source: data_driven; not separately confirmed). Rationale: Median-target FEVD among set-identified domestic shocks is not representative
- Decision: Flags (1) and (2) are class-3 issues: remedies proposed to the user as gated sensitivity runs; baseline kept (source: parametric; not separately confirmed). Rationale: Identification changes would move results toward expected signs/magnitudes
- Flag: Sensibility-driven revisions so far: 0
- Flag: Bands for US-yield shock responses widen with horizon (near-unit-root draws)

### sensibility_check (iteration 2, 2026-12-04T10:25:00Z)

- Inputs: User: 'yes' to fix A (BI-shock timing restriction) and fix B (rename baseline US shock; sign-identified global block) as sensitivity runs alongside the unchanged baseline
- Outputs: Baseline unchanged; final baseline runs (v1, v2) executing from commit 8856f5d. Sensitivities run on v2: sens_bi_timing, sens_foreign_signs
- Decision: Fix A: bi_tightening gets zero impact on gdp and cpi; gdp<0, cpi<0 imposed at horizon 1 only (restriction_horizons=2); rupiah free (source: user; confirmed by user). Rationale: Standard quarterly timing assumption: policy affects activity and prices with at least a one-quarter lag; addresses GDP -3.3 to -4.1% per 100 bp on impact
- Decision: Fix B: baseline 'us_rate' shock relabelled 'US 2-year yield shock (Fed policy and US growth news)' (label only). Sensitivity replaces the recursive global block with signs at h0-h1: us_tightening {us2y+, vix+, usd+}, us_growth_news {us2y+, vix-}, global_risk {vix+, us2y-, usd+}, commodity_tot {ctot+} (source: user; confirmed by user). Rationale: Recursive US-yield shock behaves like growth news (rupiah +, GDP +, CDS -); sign patterns follow the policy-vs-information literature (stock prices proxied by the VIX)
- Flag: Sensibility-driven revisions: 2 (both run as labelled sensitivities; first-pass baseline kept and reported)
- Flag: Bands remain conditional on this specification search

### estimation (iteration 3, 2026-12-04T10:35:00Z)

- Inputs: Fix A/B launched; probe acceptance: A 0.11%, B 0.007% (joint)
- Outputs: sens_bi_timing (A) at the 2M cap; sens_foreign_signs (B) joint run at the 2M cap (~140 draws expected) plus a fast global-block-only run (domestic signs dropped; 1,000 draws, acceptance 5.8%) saved as v2_sens_foreign_signs_globalonly
- Decision: B global-block shortcut (source: parametric; not separately confirmed). Rationale: With every domestic shock zero on the global block, the global shocks lie in a fixed 4-d subspace whose rotation is independent of the domestic rotation for given parameters; domestic signs only reweight parameter draws. Cross-check against the joint run when it finishes.
- Decision: Robustness runs on v2 (Stage 2-approved list + method-required reversal): lambda_1=0.1, pre-COVID 2006Q1-2019Q4, p=1, p=3, VIX first, bond/equity shocks split (bond_outflow {bond-, idr+}, equity_outflow {eq-, idr+}, replacing portfolio_outflow and other_domestic_3), domestic shock order reversed; 500 draws each (source: user; confirmed by user). Rationale: User-approved robustness plan (Stage 2); lib docs require checking the reversed order of shocks with equal zero counts; 500 draws halves run time for comparisons
- Decision: replicate.py saves accepted draws (irf_draws.npz, float32); v2 baseline to be re-run with the same seed after the current run finishes (identical draws) so 25 bp BI-hike scalings can be done per draw (source: parametric; not separately confirmed). Rationale: Per-draw normalisation needs the draws; ratio of medians is invalid
- Flag: B (global-only) preliminary: Fed tightening -> rupiah +1.1% impact, +1.4% at 1q (68% excl. 0), bond outflow 0.45% GDP, CDS +7%, BI rate +8 bp; US growth news -> rupiah ~0, GDP +0.15-0.21, CDS -7%; no separate dollar shock in this scheme

### sensibility_check (iteration 3, 2026-12-04T11:35:00Z)

- Inputs: Final baseline v2/v1 (1,000 draws); fix A (1,000 draws); fix B global-block-only (1,000 draws); fix B joint and robustness runs still running
- Outputs: Baseline final matches preliminary. Fix A: 1-s.d. BI shock +10 bp; GDP -0.03 to -0.05%, CPI -0.05 to -0.10% (per 25 bp: GDP peak -0.18% [16-84: -0.67, -0.05], CPI -0.24% at 4q); rupiah +0.3 to +0.5% per s.d. (+0.6 to +1.1% per 25 bp), 68% band about -2% to +5.6%. Fix B: Fed tightening (us2y +19 bp, VIX +11%, USD +1.2%) -> rupiah +1.1% impact, +1.4% at 1q (68% 0.5-2.2), bond outflow 0.45% of GDP, CDS +7%, reserves -1.5 to -2.0%, BI rate +8-9 bp; US growth news -> rupiah ~0, GDP +0.15-0.21%, CDS -7%. Rupiah variance shares in B: Fed tightening 7-10% (68% 1-26), growth news 4-9%, risk-off 10-16%, commodity 6-7%.
- Decision: Verdict: global-shock results pass; BI-rate effect on the rupiah inconclusive under both identifications (median sign differs, bands straddle zero widely); fix A gives plausible output/price magnitudes; baseline US shock is US growth news, a genuine Fed tightening weakens the rupiah (source: data_driven; not separately confirmed). Rationale: Stage 5 checks
- Flag: Median depreciation after BI tightening under fix A is not significant (exchange-rate puzzle not established)
- Flag: Domestic-shock variance shares are prior-dominated (uniform rotations); only the global/domestic total is data-pinned
- Flag: report.py drafted; VARReport.add_diagnostics docstring names research_log['diagnostics'] but needs the {per_equation, system} layout (tool-review item)

### sensibility_check (iteration 4, 2026-12-04T11:40:00Z)

- Inputs: User: 'yes' to the Stage 5 assessment and report plan
- Outputs: Stage 5 closed. Report: baseline v2 as main specification; fixes A and B alongside and labelled; fix A leads for BI-hike magnitudes with baseline shown; search disclosed (2 sensibility-driven revisions, bands conditional on them)
- Decision: Accept Stage 5 verdict and report plan (source: user; confirmed by user). Rationale: User confirmation

### estimation (iteration 4, 2026-12-04T11:45:00Z)

- Inputs: Fix B joint run (83 band draws of 2,000,000 rotations; 109 at point parameters) vs global-block-only run (1,000 draws)
- Outputs: Medians and 68% bands agree closely for all four global shocks (e.g. Fed tightening -> rupiah +1.42 vs +1.36 at 1q; CDS +7.05 vs +7.43 on impact); the shortcut is validated and the 1,000-draw run is used for fix B in the report

### final_results (iteration 1, 2026-12-04T12:08:00Z)

- Inputs: Baseline v2 (1,000 draws, saved draws), v1, fix A, fix B (joint 83 draws; global-only 1,000 draws), robustness runs at 500 draws: lambda_1 0.1, pre-COVID, 1 lag, 3 lags, VIX first, split flows, reversed domestic order
- Outputs: outputs/report.html and outputs/research_log.md. Key findings: global shocks 47-49% of USD/IDR forecast-error variance (36-59% at 5 years), dollar alone 26-27% short-run; dollar +2.6% -> rupiah +2.2% at 1q; risk-off -> +1.3-1.6%, bond outflow 0.7% GDP; Fed tightening (fix B) -> +1.1-1.4%; outflow of 1% GDP -> +1.75% at 1q, reserves -2.4 to -2.6%, BI rate unchanged; FX sales of 1% of reserves -> -0.7% (direction imposed); BI hike: no reliable rupiah effect in any run; GDP per 25bp -1.25% baseline (implausible) vs -0.18% fix A. Reversed domestic order changes no rupiah response by more than ~0.1 pp.
- Decision: Audience: policy-oriented research note (plain-language narrative, policy implications section, ranges stated as 16th-84th percentiles) (source: parametric; not separately confirmed). Rationale: The question asks how the rupiah can be controlled; no journal or audience named, so the orchestrator default for a policy question was used
- Decision: Report structure: baseline as main specification; fixes A and B alongside and labelled; fix A leads for BI-hike magnitudes; specification search disclosed (source: user; confirmed by user). Rationale: User accepted the Stage 5 assessment and report plan
- Decision: Policy-lever charts as small multiples (one panel per variable); fix A overlay restricted to domestic variables (source: parametric; not separately confirmed). Rationale: Overlapping bands were unreadable; global-block responses to domestic shocks are zero up to 1e-5 noise that autoscaled panels magnified
- Decision: Total global variance share computed draw by draw (median and 16th-84th) in the main table; robustness table keeps point-parameter totals (not all robustness runs saved draws) (source: parametric; not separately confirmed). Rationale: Point-parameter total (44% at 20q) and the sum of per-shock medians (38%) disagreed; the per-draw total (47%) is the consistent measure
- Decision: Communication sensibility check: four narrative claims tightened (risk-off effect fades rather than fully reverses; 2014-15 slide 'mostly' the dollar; pre-COVID comparison refers to the same-quarter GDP response; residual-autocorrelation caveat added with the 3-lag result) (source: data_driven; not separately confirmed). Rationale: Each claim checked against the tables; these overstated or omitted uncertainty
- Decision: run_sensitivities.py added to reproduce fixes A and B (including the global-only fix B run) and all robustness runs (source: parametric; not separately confirmed). Rationale: These had been run from scratch files that do not survive the session
- Flag: 3-lag run removes residual autocorrelation in the us2y and bi_rate equations and lowers the global share to 42/35% (h4/h20); disclosed in the narrative
- Flag: Correction: earlier log text said the fix B joint run had 109 band draws; it had 83 (109 at point parameters). Corrected in estimation iteration 4
- Flag: Correction disclosed to user earlier: baseline 25bp GDP trough is -1.25% median (range 0.4-4%), not 0.8-1%
- Flag: Timestamps of entries 10-17 and of v2 in version_history were estimated wrongly when written (some lay after the time of this entry); reconstructed from output-file modification times (prelim runs 10:12, fix A 11:13, fix B joint 11:33, baseline with draws 11:43), accurate to about 10 minutes

### disposition (iteration 1, 2026-12-04T13:40:55Z)

- Inputs: Stage 7 proposal: save as application in the existing folder, add README.md, commit the session records to session_log/ (public repository)
- Outputs: README.md added; session_research_log.json, research_log.md and run_state.json copied to session_log/; run closed
- Decision: Disposition: save as application at scripts/applications/idr_usd_determinants_bvar/, with README and committed session records (source: user; confirmed by user). Rationale: Mode C research design, novel specification; sensibility checks passed after fixes A and B; rerunnable when new data arrive
- Flag: User-supplied pre-2014 CDS stays local (data/staging/idr/user_cds_quarterly.csv, gitignored); README explains where to put it

### tool_review (iteration 1, 2026-12-04T13:40:55Z)

- Inputs: Helper functions in fetch_data.py, replicate.py, report.py, run_sensitivities.py
- Outputs: 3 flagged to skills/research-log/tools_to_promote.yaml (gitignored); rest kept ad hoc; no lib change
- Decision: Flag fevd_from_draws, rate_path_scenario (after generalising) and the BIS/IMF fetch branches; keep the rest ad hoc (source: user; confirmed by user). Rationale: Orchestrator tool-review signals; promotion needs an explicit developer session
- Flag: lib gap: zero_sign_restricted_irf cannot return its accepted draws; replicate.identify() captures them by patching IRFContainer.from_draws
- Flag: lib gap: VARReport.add_diagnostics docstring names research_log['diagnostics'] but needs the {per_equation, system} layout; report.diagnostics_table_input() adapts
- Flag: lib gap: no marginal likelihood for the asymmetric (block-exogeneity) Minnesota path; lambda_1 was chosen on the symmetric GLP criterion

### revision (iteration 3, 2026-12-04T14:58:59Z)

- Inputs: Methodological comment on the paper: the global-only fix B run weights parameter draws by the global acceptance rate a_G(theta) alone, while the joint sampler weights them by a_G(theta) a_D(theta); 83 joint draws do not establish equivalence
- Outputs: Comment confirmed in lib: zero_sign_restricted_irf cycles parameter draws round-robin with one rotation per attempt, so accepted draws are weighted by the joint acceptance rate. Matched construction from the baseline's 1,000 accepted draws (theta ~ p(theta) a_D(theta)), 100 Haar global rotations each: 5,882 draws, effective sample 857 baseline draws; baseline global sign check passes at 4000/4000 parameter draws, so the construction is exact. Fed tightening -> IDR at 1q: matched +1.43 [0.53, 2.27], global-only +1.36 [0.48, 2.22], joint (83 draws) +1.42 [0.48, 2.19]. Recursive global responses under p(theta) vs a_D-weighted draws are the same (USD -> IDR at 1q +2.17 in both): a_D barely tilts theta.
- Decision: Report fix B from the matched construction (run_sensitivities.run_fixb_matched); keep the global-only and 83-draw joint runs as comparisons; revise paper section 5.2, Figure 3, Table 6 (fix B domestic responses now shown) and Appendix A; disclose in section 4.4 that ARRW importance weights are not applied (source: parametric; not separately confirmed). Rationale: The matched draws target the joint posterior exactly; the global-only run is an approximation
- Flag: outputs/report.html and report.py still show the global-only fix B (Stage 6 artifact, not regenerated)

### revision (iteration 4, 2026-12-04T15:02:57Z)

- Inputs: User: regenerate the HTML report too and merge the PR
- Outputs: report.py uses the matched fix B for the overlay charts and lists it first in the robustness table, with the direct joint run (83 draws) and the global-only run as comparisons; narrative.md fix B numbers updated (rupiah 1.1-1.4%, 1q range 0.5-2.3%, CDS about 8%, BI about 10 bp); outputs/report.html regenerated with no console errors
- Decision: Report the matched fix B in the HTML report as in the paper (source: user; confirmed by user). Rationale: Same posterior in both outputs
