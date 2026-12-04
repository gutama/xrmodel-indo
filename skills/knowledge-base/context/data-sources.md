# Local data sources: Indonesia

> **Status: DRAFT (2026-12-04).** Reachability tested from the agent's cloud
> sandbox on 2026-12-04; coverage end dates as observed that day.

## Primary sources
- Bank Indonesia (BI): SEKI statistical tables (bi.go.id). The sandbox got an
  empty reply, so the user must download manually.
- BPS (Statistics Indonesia): national accounts, CPI.
- DJPPR (Ministry of Finance debt office): daily ownership of tradable
  government bonds (SBN) by investor type, including foreign holdings. The
  sandbox failed TLS verification, so the user must download manually.
- IDX / KSEI: foreign net buying of equities. IDX refused access (403) from
  the sandbox.

## Variable mapping (reachable without keys)

| Concept | Source | Series / key | Freq | Coverage seen | Notes |
|---|---|---|---|---|---|
| IDR per USD | BIS WS_XRU | `M.ID.IDR.A` | M | 1990-01 → 2026-11 | period average |
| BI policy rate | BIS WS_CBPOL | `M.ID` | M | → 2026-11 | end of period; 2016-08 instrument break |
| Interbank/immediate rate | FRED (OECD MEI) | `IRSTCI01IDM156N` | M | → 2026-10 | equals the policy rate in this vintage |
| CPI | BIS WS_LONG_CPI | `M.ID.628` | M | → 2026-10 | not seasonally adjusted |
| Real GDP (SA, IDR) | FRED (IMF) | `NGDPRSAXDCIDQ` | Q | 2000Q1 → 2026Q2 | not annualised |
| Nominal GDP (SA, IDR) | FRED (IMF) | `NGDPSAXDCIDQ` | Q | → 2026Q2 | for scaling flows |
| FX reserves excl. gold (USD mn) | FRED (IMF IFS) | `TRESEGIDM052N` | M | → 2026-09 | |
| Portfolio debt inflows (USD) | IMF BOP 21.0.0 | `IDN.L_NIL_T.P_F3.USD.Q` | Q | 2004Q1 → 2026Q3 | non-resident net purchases; includes FX global bonds |
| Portfolio equity inflows (USD) | IMF BOP 21.0.0 | `IDN.L_NIL_T.P_F5.USD.Q` | Q | 2004Q1 → 2026Q3 | equity and investment-fund shares |
| Commodity terms of trade | IMF CTOT 5.0.1 | `IDN.CEMPI_CTOTXM_GDP.R_RW_IX.M` | M | 2004-01 → 2026-07 | net-export weighted (Gruss-Kebhaj) |
| FX intervention proxy | IMF WPFXI 1.0.2 | `IDN.FXI_BROAD_PROXY_USD.M` | M | 2004-01 → 2024-12 | Adler et al.; ends 2024 |

IMF portal API: `https://api.imf.org/external/sdmx/2.1/data/<agency>,<flow>,<version>/<key>`
with header `Accept: application/vnd.sdmx.data+csv;version=1.0.0`.

## International data
- US 2-year yield `GS2`, broad USD index `TWEXBGSMTH` (from 2006-01), VIX
  `VIXCLS`: FRED public CSV endpoint (no API key in the sandbox).

## Data quirks
- Policy rate: 125 bp level break on 2016-08-19 (see policy-regime.md).
- BOP portfolio debt liabilities mix rupiah SBN flows, BI securities (SRBI)
  and government FX bonds issued abroad (lumpy). DJPPR foreign SBN holdings
  give a rupiah-only bond-flow measure, but need a manual download.
- CPI is not seasonally adjusted; Lebaran is a moving holiday.
