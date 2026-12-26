# Research log: policy mix, credibility and the rupiah

## Versions

- **v1** (2026-12-26): closed

## Decisions by stage

### 0b-1: triage and model selection (iteration 1, 2026-12-26T05:33:51Z)

- Inputs: Draft plan pasted by the user; revised plan approved
- Outputs: Mode C, three blocks, one primary test each
- Decision: Panel local projections, event study, panel DOLS (source: parametric (no dictionary match); confirmed by user). Rationale: Each block answers one question left open by the fourth study.

### 2: specification (iteration 1, 2026-12-26T05:33:51Z)

- Inputs: Approved plan; event dates checked in public sources
- Outputs: config.yaml, code and simulated-data tests; session_log/design_precision.md
- Decision: Block 1 compares all rate increases, not only those under pressure (source: user; confirmed by user). Rationale: As first drafted it detected 7.9 points against a preset limit of 5.
- Decision: Block 3 tests central bank claims only; governance descriptive (source: user; confirmed by user). Rationale: The joint test detected only 17 points.
- Decision: Pressure defined by each currency's own standard deviation instead of a fixed 5 percent (source: parametric; not separately confirmed). Rationale: A fixed cut-off would select the most volatile currencies; set before any estimate.
- Decision: Nine adverse and eight neutral events chosen by a fixed rule; two-sided tests (source: parametric; not separately confirmed). Rationale: Avoids choosing events by the market's reaction.
- Decision: Block 2 uses the baseline-anchored estimator (source: parametric; not separately confirmed). Rationale: It was the preferred reading after review of the fourth study.
- Flag: Some press reports read while checking dates mentioned market reactions to a few events before the list was fixed.
- Flag: The rupiah's level path and the fourth study's 2025 gap were known when the design was written.
- Flag: No estimate was computed before this commit.

### 3: data (iteration 1, 2026-12-26T05:33:51Z)

- Inputs: BIS, IMF, World Bank, External Wealth of Nations, Yahoo Finance
- Outputs: data/staging/idr/cr/ (gitignored)
- Decision: Stage under data/staging/idr/cr/ (source: user; confirmed by user). Rationale: Approved with the plan.
- Flag: Central bank claims: none for China; India from October 2016; Russia ends January 2022; Czechia, Hungary and Poland end May 2025

### 4: estimation (iteration 1, 2026-12-26T05:40:10Z)

- Inputs: Specification committed in f92cc11; code unchanged since (session_log/spec_hashes.txt)
- Outputs: Main tests: policy mix -0.3 (p 0.86); news at five days 0.46 (p 0.04); claims -0.2 points (p 0.76). Holm: 1.00, 0.13, 1.00
- Flag: No lib function used: the panel projection with a restricted wild cluster bootstrap, placebo event study and panel DOLS are not in lib

### 5: sensibility (iteration 1, 2026-12-26T05:40:10Z)

- Inputs: Outputs of the three blocks
- Outputs: outputs/posthoc.json
- Decision: Two post hoc checks: other days in 2024-26 and the day before the baseline (source: data-driven; not separately confirmed). Rationale: A drifting rupiah or a leak could mimic a news effect; neither does on day one.
- Decision: Report the one-day effect as secondary, not as the headline test (source: specification; not separately confirmed). Rationale: Five days was fixed as the main horizon; results do not change that.
- Flag: Central bank claims have the wrong sign in the long-run model, not distinguishable from zero
- Flag: BI claims on government barely grew in 2026, so the 2026 increases count as made with steady claims
- Flag: Brazil supplies 48 of 116 increases with rising claims
- Flag: The April 2026 MSCI notice has only 5 comparable placebo dates
- Flag: Jakarta index fell about 12 percent on 16 October 2026; confirmed in press reports

### 6: results (iteration 1, 2026-12-26T05:40:10Z)

- Inputs: Outputs
- Outputs: README.md, paper/paper.pdf (12 pages)
- Flag: Full rerun reproduced every output file exactly; 6 study tests and the repository's documentation checks pass

### 7: disposition (iteration 1, 2026-12-26T06:09:48Z)

- Inputs: User approved the proposal
- Outputs: Saved as application; pull request to main
- Decision: Save as application (source: user; confirmed by user). Rationale: Mode C novel specification; checks passed.

## Disposition

- save_as_application (2026-12-26T06:09:48Z): Mode C novel specification; checks passed
