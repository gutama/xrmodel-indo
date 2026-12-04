# Policy regime: Indonesia

> **Status: accepted by the user as sufficient (2026-12-04); agent-drafted.** Agent-drafted
> from parametric knowledge; items marked *(verify)* are least certain.

## Current regime
- Framework: flexible inflation targeting with a managed float. BI's mandate
  (Law 4/2023, P2SK) covers rupiah stability (prices and exchange rate),
  payment-system stability and financial-system stability, in support of
  sustainable growth *(verify wording)*.
- Instrument: BI policy rate ("BI-Rate"), operationally the 7-day reverse
  repo rate since 19 Aug 2016.
- FX tools: "triple intervention", meaning spot FX, domestic non-deliverable
  forwards (DNDF, since Nov 2018) and secondary-market purchases of
  government bonds (SBN). Also SRBI (rupiah securities, Sept 2023) and
  SVBI/SUVBI (FX securities, Nov 2023).
- Macroprudential and capital-flow tools: hedging, liquidity and rating rules
  on corporate external debt (since 2014); export-proceeds retention
  (DHE SDA): 30% for 3 months from Aug 2023, raised to 100% for 12 months
  from 1 Mar 2025 *(verify)*.
- Communication: monthly Board of Governors statement.

## Historical regimes
- Before Aug 1997: crawling band against the USD. Do **not** pool with
  later data.
- Aug 1997 to Jun 2005: float, monetary-base targeting, then a transition to
  inflation targeting.
- Jul 2005 to Aug 2016: inflation targeting with the BI Rate as policy rate.
- Aug 2016 onward: inflation targeting with the 7-day reverse repo rate as
  policy rate.
- 2020-2022: burden sharing (BI primary-market SBN purchases), a fiscal
  dominance concern for the risk premium.

## Implications for modelling
- Start exchange-rate models no earlier than 2005-Q3 (inflation targeting).
  Never pool across 1997-98.
- **Policy-rate splice:** the BIS/OECD policy-rate series drops 125 bp in
  Aug 2016 (BI Rate 6.50% → BI7DRR 5.25%) because of the instrument switch,
  not a policy easing. Splice it by subtracting 1.25 pp from values before
  Aug 2016, the BI Rate–BI7DRR spread BI announced in 2016 *(verify)*, or
  use a level-shift dummy.
- BI leans against depreciation. It raises rates and sells FX *when the
  rupiah weakens*, so rate–exchange-rate co-movement is dominated by reverse
  causality. Identification must separate policy shocks from BI's reaction.
- FX reserves move with intervention but also with valuation, government
  global-bond proceeds and debt service. They are a noisy proxy for
  intervention.
