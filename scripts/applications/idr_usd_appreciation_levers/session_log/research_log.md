# Research log: what would make the rupiah appreciate?

## Versions

- **v2** (2026-12-26): closed

## Decisions by stage

### 0b-1: triage and model selection (iteration 1, 2026-12-26T04:09:12Z)

- Inputs: Request: make a new research to strengthen USD/IDR and make it appreciate
- Outputs: Mode C, three-part design
- Decision: Read as rupiah appreciation (USD/IDR falling); the paper asks which levers work, not a predetermined answer (source: user; confirmed by user). Rationale: The request says appreciate.
- Decision: Parts A diagnosis, B synthetic DiD of measures, C panel equilibrium exchange rate (source: parametric (no dictionary match); confirmed by user). Rationale: Papers 1-3 did not evaluate specific measures or the long-run anchor. Alternatives: B only; C only.
- Flag: Stages 0-3 entries were written to the log after estimation because the log helper failed; the design they describe is in commit 19ac33f, made before estimation.

### 2: specification (iteration 1, 2026-12-26T04:09:12Z)

- Inputs: Approved design; dates checked in public sources
- Outputs: config.yaml, code hashed before any estimate: 3cd22b6109badfb6 config.yaml; f240f3b0e7c971fb common.py; 8d3265a0bc7a907f block_a_diagnosis.py; fcd1ab03f55cc01f block_b_measures.py; fc79299ea511b76c block_c_anchor.py; f7646abed423b265 fetch_data.py
- Decision: Eleven measures. Three added to the approved list before estimation: SRBI dated at its 24 Aug 2023 announcement; PP 21/2026 retention via state banks (in force 1 Jun 2026); the 16 Dec 2026 hike (source: data-driven; not separately confirmed). Rationale: Found while verifying dates; same class of measure.
- Decision: Twelve donors quoted at the ECB fixing instead of all 20 currencies (source: knowledge base (paper 2); not separately confirmed). Rationale: Same quotation instant as the rupiah; CNY, TRY, RUB excluded.
- Decision: Inference: placebo dates 2010-2023 after similar 20-day pressure; Holm across measures; pooled tests (source: parametric; not separately confirmed). Rationale: Measures are adopted when the rupiah is weak, so ordinary dates are the wrong comparison.
- Decision: Panel DOLS with country and year effects, lagged stock variables, 19 countries 2000-2025; PMG check (source: parametric; not separately confirmed). Rationale: Year effects replace partner weighting; lags limit valuation feedback. Alternatives: Partner-weighted fundamentals.
- Flag: The analyst knew the rupiah's level path 2019-2026 and the policy dates when writing the design, but had computed no effect.

### 3: data (iteration 1, 2026-12-26T04:09:12Z)

- Inputs: BIS bulk files, IMF, World Bank, EWN Oct 2026, FRED; public CDS staged for paper 1
- Outputs: data/staging/idr/st/ (gitignored); daily to 2026-12-21, REER to 2026-11, annual to 2025
- Decision: Store under data/staging/idr/st/, recipe fetch_data.py kept in the application (source: user; confirmed by user). Rationale: Approved with the design.
- Flag: BIS query API returned 503; bulk files used
- Flag: Korean debt starts 2011 in the IMF source, Chinese net foreign assets or debt 2004: unbalanced panel
- Flag: Public CDS ends May 2026

### 4: estimation (iteration 1, 2026-12-26T04:09:12Z)

- Inputs: Blocks A, B, C as committed
- Outputs: outputs/a_*, b_*, c_*; 5 simulated-data tests pass; no lib function used (no panel DOLS, pooled mean group or synthetic DiD in lib)
- Flag: Files unchanged since commit 19ac33f (hashes match)
- Code: replicate.py

### 5: sensibility (iteration 1, 2026-12-26T04:09:12Z)

- Inputs: First-pass results
- Outputs: Baseline kept; no sensibility-driven revision of the main estimates; block_d_posthoc.py added
- Decision: Regional factor for India and the Philippines (source: post hoc; not separately confirmed). Rationale: Peers have large own parts too.
- Decision: Packages compared with all placebo dates (source: post hoc; not separately confirmed). Rationale: Only 2 pressure-matched dates in 2026.
- Decision: Terms-of-trade illustration 10 -> 2 points (source: post hoc; not separately confirmed). Rationale: 10 points is about 10% of GDP.
- Decision: Six BI rate cuts tested; eleven variants of the gap (source: post hoc; not separately confirmed). Rationale: Own part grew while BI cut; undervaluation needs robustness.
- Flag: SDID point estimates include part of the pre-measure weakening; placebo bands allow for it
- Flag: Retention estimates have the wrong sign, confounded by April 2025
- Flag: SDID and synthetic control disagree at 60 days after June 2026
- Flag: Resampling bands of all long-run coefficients include zero

### 6: results (iteration 1, 2026-12-26T04:09:12Z)

- Inputs: outputs/
- Outputs: paper/paper.pdf (12 pages), README.md; full rerun reproduces every number; no HTML report (paper is the agreed output)
- Flag: Stage 7 disposition awaits the user

### 7: disposition and tool review (iteration 1, 2026-12-26T04:10:06Z)

- Inputs: User accepted the results and asked for a pull request
- Outputs: Run closed
- Decision: Save as application; no dictionary entry (source: user; confirmed by user). Rationale: Novel Mode C design with no source paper.
- Decision: Queue sdid and panel_dols_pmg for possible promotion; keep all other helpers ad hoc; scripts/lib unchanged (source: parametric; not separately confirmed). Rationale: Generic estimators missing from lib.

### 4-6: revision after PR review (iteration 2, 2026-12-26T04:52:36Z)

- Inputs: Review on gutama/xrmodel-indo#4; JDIH Kemenkeu pages for PP 2/2026 and PP 21/2026; BI release of 9 June 2026
- Outputs: Blocks rerun, paper rebuilt (13 pages), README updated
- Decision: Replace PP 21/2026 with PP 2/2026, dated at enactment (14 Jan 2026) (source: user; confirmed by user). Rationale: First run used the wrong regulation; enactment matches the earlier steps. In-force dating gives -3.3 at 20 days, Holm p 0.07, reported in the paper; the user chose after seeing both.
- Decision: 2026 package starts 20 May instead of 6 May; pressure-matched placebos used again (source: user; confirmed by user). Rationale: Follows from the event correction.
- Decision: Baseline-anchored estimates, 80% power threshold, wider gap band, subset-consistent latest gap, concentrated PMG standard errors, lag in the regional split, bootstrap off-by-one, CDS download (source: user; confirmed by user). Rationale: Review findings, each reproduced before being accepted.
- Decision: Keep differences within 2000-2025 as baseline; report 1998 start as a variant (source: parametric; not separately confirmed). Rationale: Pre-specified choice is not changed by results.
- Flag: Turkey's adjustment coefficient is positive (+0.02)
- Flag: Pooled bands draw placebos independently across overlapping windows; noted, not changed
- Flag: The regulations were read as JDIH summary pages, not the full legal text

## Disposition

- save_as_application (2026-12-26T04:10:06Z): Mode C novel specification; checks passed
