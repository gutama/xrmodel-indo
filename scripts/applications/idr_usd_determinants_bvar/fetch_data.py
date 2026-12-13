"""
Data recipe for the USD/IDR determinants BVAR (quarterly, Indonesia).

Downloads the raw series from their public sources (no API keys), saves the
raw files to ``data/staging/idr/`` (gitignored), aggregates monthly and daily
series to quarterly averages, and registers the quarterly panel in the
cache-on-fetch store ``data/idr_quarterly/`` through
``lib.fetch_data(api="csv_file")``.

Sources (see skills/knowledge-base/context/data-sources.md):
  * BIS SDMX v2 API: IDR/USD, BI policy rate, CPI
  * IMF data portal (SDMX 2.1): BOP portfolio flows, commodity terms of
    trade (CTOT), FX intervention proxy (WPFXI)
  * FRED public CSV endpoint: US 2y yield, broad USD index, VIX, Indonesian
    real and nominal GDP, FX reserves
  * Sovereign CDS 5Y (bp), spliced from two pieces with no overlap:
      - 2000Q1-2013Q4: quarterly series supplied by the user (pasted in the
        session; from an internal Bank Indonesia model, not public), kept at
        data/staging/idr/user_cds_quarterly.csv.
        Not distributed: copy it there before running.
      - 2014-01 onward: Bank Indonesia "Domestic Indicators: Indonesia 5-Year
        CDS" (monthly), read from the CSIS Fiscal Dashboard registry page, which
        embeds the full series (its JSON API link points to a local server).
        Values cross-checked against CEIC's description of the same BI series.

Raw values only: no splice, seasonal adjustment or scaling happens here.
Those are specification choices and live in replicate.py / config.yaml.

Run from the repository root:
    python scripts/applications/idr_usd_determinants_bvar/fetch_data.py
    (add --stage-only to download and build the panel without registering
    it in the cache; that step needs the lib dependencies; add --cds-only to
    reuse the staged downloads and refresh only the CDS column)
"""

from __future__ import annotations

import io
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent.parent.parent
sys.path.insert(0, str(HERE.parent.parent))

STAGING = PROJECT_ROOT / "data" / "staging" / "idr"
DATASET_ID = "idr_quarterly"
START = "2004-01-01"

BIS = "https://stats.bis.org/api/v2/data/dataflow/BIS/{flow}/1.0/{key}?startPeriod=2004-01&format=csv"
IMF = "https://api.imf.org/external/sdmx/2.1/data/{flow}/{key}?startPeriod=2004"
FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={code}"
CSIS_CDS = ("https://index.csis.or.id/registry/"
            "domestic-indicators-indonesia-5-year-credit-default-swap-monthly-monthly")
USER_CDS = STAGING / "user_cds_quarterly.csv"
CDS_SPLICE_QUARTER = "2014Q1"     # first quarter taken from the BI monthly series

# alias -> (source, flow/code, key, native frequency, description)
SPEC = {
    # foreign block
    "us2y":        ("fred", "GS2", None, "M", "US 2-year Treasury yield, % (monthly avg)"),
    "usd_broad":   ("fred", "TWEXBGSMTH", None, "M", "Nominal broad USD index, Jan 2006=100"),
    "vix":         ("fred", "VIXCLS", None, "D", "CBOE VIX, daily close"),
    "ctot":        ("imf", "IMF.RES,CTOT,5.0.1", "IDN.CEMPI_CTOTXM_GDP.R_RW_IX.M", "M",
                    "Indonesia commodity net-export price index (net exports/GDP weights, rolling), Jun 2012=100"),
    # domestic block
    "rgdp":        ("fred", "NGDPRSAXDCIDQ", None, "Q", "Real GDP, SA, IDR, not annualised"),
    "ngdp":        ("fred", "NGDPSAXDCIDQ", None, "Q", "Nominal GDP, SA, IDR, not annualised"),
    "cpi":         ("bis", "WS_LONG_CPI", "M.ID.628", "M", "CPI index, not SA"),
    "bi_rate":     ("bis", "WS_CBPOL", "M.ID", "M", "BI policy rate, % end of month (2016-08 instrument break)"),
    "bop_debt":    ("imf", "IMF.STA,BOP,21.0.0", "IDN.L_NIL_T.P_F3.USD.Q", "Q",
                    "Portfolio investment liabilities, debt securities, net incurrence, USD"),
    "bop_equity":  ("imf", "IMF.STA,BOP,21.0.0", "IDN.L_NIL_T.P_F5.USD.Q", "Q",
                    "Portfolio investment liabilities, equity & fund shares, net incurrence, USD"),
    "idr_usd":     ("bis", "WS_XRU", "M.ID.IDR.A", "M", "IDR per USD, monthly average"),
    "reserves":    ("fred", "TRESEGIDM052N", None, "M", "Total reserves excl. gold, USD mn"),
    # not in the VAR: external check on the identified FX-sales shock
    "fxi_proxy":   ("imf", "IMF.STA,WPFXI,1.0.2", "IDN.FXI_BROAD_PROXY_USD.M", "M",
                    "IMF FX intervention proxy (Adler et al.), USD mn; ends 2024-12"),
}


def _get(url: str, accept: str | None = None, tries: int = 4) -> bytes:
    headers = {"User-Agent": "macro-research-client/1.0"}
    if accept:
        headers["Accept"] = accept
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120) as r:
                return r.read()
        except Exception as exc:  # network hiccup: retry with backoff
            if i == tries - 1:
                raise RuntimeError(f"download failed: {url}: {exc}") from exc
            time.sleep(2 ** (i + 1))
    raise AssertionError("unreachable")


def _period_to_ts(p: str) -> pd.Timestamp:
    p = str(p)
    if "-Q" in p:
        y, q = p.split("-Q")
        return pd.Timestamp(int(y), 3 * int(q) - 2, 1)
    if "-M" in p:
        y, m = p.split("-M")
        return pd.Timestamp(int(y), int(m), 1)
    return pd.Timestamp(p)


def fetch_raw(alias: str) -> pd.Series:
    src, code, key, _, _ = SPEC[alias]
    if src == "fred":
        raw = _get(FRED.format(code=code))
        df = pd.read_csv(io.BytesIO(raw), na_values=["."])
        s = pd.Series(df.iloc[:, 1].values, index=pd.to_datetime(df.iloc[:, 0]), name=alias)
    elif src == "bis":
        raw = _get(BIS.format(flow=code, key=key))
        df = pd.read_csv(io.BytesIO(raw))
        s = pd.Series(df["OBS_VALUE"].values, index=df["TIME_PERIOD"].map(_period_to_ts), name=alias)
    elif src == "imf":
        raw = _get(IMF.format(flow=code, key=key), accept="application/vnd.sdmx.data+csv;version=1.0.0")
        df = pd.read_csv(io.BytesIO(raw))
        if "SCALE" in df and df["SCALE"].dropna().nunique() > 1:
            raise ValueError(f"{alias}: mixed SCALE values {df['SCALE'].unique()}")
        s = pd.Series(df["OBS_VALUE"].values, index=df["TIME_PERIOD"].map(_period_to_ts), name=alias)
    else:
        raise ValueError(src)
    (STAGING / f"raw_{alias}.csv").write_bytes(raw)  # provenance: exact bytes received
    return s.astype(float).sort_index().dropna()


def to_quarterly(s: pd.Series, freq: str) -> pd.Series:
    """Quarterly average; index = first day of the quarter's last month (FRED-QD convention)."""
    q = s.groupby(s.index.to_period("Q"))
    if freq == "Q":
        out = q.last()
    else:
        # complete quarters only: all 3 months (monthly); for daily data, at
        # least 50 trading days AND an observation in the quarter's last month
        if freq == "M":
            keep = q.count() == 3
        else:
            last_month = q.apply(lambda x: x.index.max().month % 3 == 0)
            keep = (q.count() >= 50) & last_month
        out = q.mean()[keep]
    out.index = out.index.to_timestamp(how="end").to_period("M").to_timestamp()
    return out[out.index >= START]


def fetch_cds_bi_monthly() -> pd.Series:
    """Bank Indonesia 5Y CDS (bp, monthly) from the series embedded in the CSIS registry page."""
    import re

    raw = _get(CSIS_CDS)
    (STAGING / "raw_cds_bi_csis.html").write_bytes(raw)
    page = raw.decode("utf-8", errors="replace")
    first = page.find('{date:"2014-01-01"')
    end = page.find("],latest:", first)
    if first < 0 or end < 0:
        raise ValueError("CSIS page layout changed: CDS observation block not found")
    obs = re.findall(r'\{date:"(\d{4}-\d{2}-\d{2})",value:([-\d.eE]+)\}', page[first:end])
    s = pd.Series({pd.Timestamp(d): float(v) for d, v in obs}, name="cds_5y").sort_index()
    months = s.index.to_period("M")
    if months.has_duplicates or len(months) != len(pd.period_range(months.min(), months.max(), freq="M")):
        raise ValueError("CDS monthly series has gaps or duplicates")
    pd.DataFrame({"date": s.index.strftime("%Y-%m-%d"), "cds_5y_bp": s.values}).to_csv(
        STAGING / "raw_cds_bi_monthly.csv", index=False)
    return s


def build_cds_quarterly() -> pd.Series:
    """Splice the user's quarterly CDS (to 2013Q4) with quarterly averages of BI's monthly CDS.

    BI quarters need all 3 months, except the LAST quarter, which is kept with
    2 of 3 months (BI's series lags; the CDS is the only variable this affects).
    """
    if not USER_CDS.exists():
        raise FileNotFoundError(f"{USER_CDS} missing: copy the user-supplied CDS file there")
    u = pd.read_csv(USER_CDS)
    user_q = pd.Series(u["cds_5y_bp"].values, index=pd.PeriodIndex(u["quarter"], freq="Q"), name="cds_5y")
    bi = fetch_cds_bi_monthly()
    g = bi.groupby(bi.index.to_period("Q"))
    n = g.count()
    keep = (n == 3) | ((n == 2) & (n.index == n.index.max()))
    bi_q = g.mean()[keep]
    splice = pd.Period(CDS_SPLICE_QUARTER, "Q")
    if user_q.index.max() != splice - 1 or bi_q.index.min() != splice:
        raise ValueError("CDS pieces do not meet at the splice quarter")
    out = pd.concat([user_q[user_q.index < splice], bi_q[bi_q.index >= splice]])
    partial = n.index.max() if n.iloc[-1] < 3 else None
    out.index = out.index.to_timestamp(how="end").to_period("M").to_timestamp()
    print(f"  cds_5y      user 2000Q1-{splice - 1} + BI monthly {bi.index.min():%Y-%m} -> {bi.index.max():%Y-%m}"
          f"{f' (last quarter {partial} from 2 months)' if partial is not None else ''}")
    return out[out.index >= START]


def main() -> int:
    STAGING.mkdir(parents=True, exist_ok=True)
    panel_path = STAGING / "quarterly_panel.csv"
    if "--cds-only" in sys.argv:
        # reuse the staged downloads; refresh only the CDS column
        panel = pd.read_csv(panel_path, index_col=0, parse_dates=True)
        panel = panel.drop(columns="cds_5y", errors="ignore")
        panel["cds_5y"] = build_cds_quarterly()
    else:
        cols = {}
        for alias, (src, code, key, freq, desc) in SPEC.items():
            s = fetch_raw(alias)
            cols[alias] = to_quarterly(s, freq)
            print(f"  {alias:<11} {src:<4} {code:<22} {freq}  {s.index.min():%Y-%m} -> {s.index.max():%Y-%m}"
                  f"  | quarterly {cols[alias].index.min():%Y-%m} -> {cols[alias].index.max():%Y-%m}")
        cols["cds_5y"] = build_cds_quarterly()
        panel = pd.DataFrame(cols)
    panel.index.name = "date"
    panel.to_csv(panel_path)
    print(f"\nStaged quarterly panel: {panel_path.relative_to(PROJECT_ROOT)}")
    if "--stage-only" in sys.argv:
        return 0
    import lib  # deferred: needs scipy/statsmodels/plotly

    df = lib.fetch_data(
        api="csv_file",
        series={a: f"{panel_path}:{a}" for a in panel.columns},
        dataset_id=DATASET_ID,
        refresh="force",
        dropna=False,
    )
    print(f"\nCached {df.shape[1]} series to data/{DATASET_ID}/ "
          f"({df.index.min():%Y-%m} -> {df.index.max():%Y-%m})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
