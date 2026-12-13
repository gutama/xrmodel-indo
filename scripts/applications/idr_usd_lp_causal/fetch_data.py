"""
Data recipe for the USD/IDR local-projection and causal-inference study
(monthly and daily, Indonesia and emerging-market peers).

Downloads raw series from public sources (no API keys) into
``data/staging/idr/lp/`` (gitignored) and builds three staged files there:

  monthly_panel.csv   one row per month: rupiah, BI rate, domestic and US
                      macro series, CDS (BI series, 2014 onward only) and
                      the US monetary-policy shock series
  fx_daily.csv        daily USD exchange rates for the rupiah and EM peers
  fomc_events.csv     one row per FOMC announcement with the JK shocks

Sources (see skills/knowledge-base/context/data-sources.md):
  * Jarocinski-Karadi (2020) MP and CBI shocks, updated to 2026 by the
    authors: github.com/marekjarocinski/jkshocks_update_fed (raw files)
  * Bauer-Swanson (2023) monetary-policy surprises, FRBSF spreadsheet
    (updated to 2023-12); read with a stdlib xlsx reader, no openpyxl
  * BIS SDMX v2 API: daily and monthly exchange rates, BI policy rate, CPI
  * IMF data portal (SDMX 2.1): commodity terms of trade, FX intervention proxy
  * FRED public CSV endpoint: US rates, IP and CPI, VIX, Brent, broad USD,
    Indonesian reserves and imports
  * Indonesia 5Y CDS, Bank Indonesia monthly series, read from the CSIS
    Fiscal Dashboard registry page (2014-01 onward). The pre-2014 quarterly
    CDS used in the companion BVAR study is NOT used here.

Raw values only: no transforms, seasonal adjustment or sample choices happen
here; those live in config.yaml and the estimation scripts.

Run from the repository root:
    .venv/bin/python scripts/applications/idr_usd_lp_causal/fetch_data.py
    Raw files already in the staging folder are kept; add --refresh to
    download everything again, or --build-only to skip downloading.
"""

from __future__ import annotations

import io
import re
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent.parent.parent
STAGING = PROJECT_ROOT / "data" / "staging" / "idr" / "lp"
START = "2004-01-01"

BIS = "https://stats.bis.org/api/v2/data/dataflow/BIS/{flow}/1.0/{key}?startPeriod={start}&format=csv"
IMF = "https://api.imf.org/external/sdmx/2.1/data/{flow}/{key}?startPeriod=2004"
FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={code}"
JK = "https://raw.githubusercontent.com/marekjarocinski/jkshocks_update_fed/main/{file}"
BS = "https://www.frbsf.org/wp-content/uploads/monetary-policy-surprises-data.xlsx"
CSIS_CDS = ("https://index.csis.or.id/registry/"
            "domestic-indicators-indonesia-5-year-credit-default-swap-monthly-monthly")

# Rupiah and emerging-market peers (BIS REF_AREA codes). The donor pool for
# the DNDF synthetic control is chosen in config.yaml, not here.
FX_AREAS = {"ID": "IDR", "IN": "INR", "PH": "PHP", "TH": "THB", "MY": "MYR",
            "KR": "KRW", "TW": "TWD", "CN": "CNY", "BR": "BRL", "MX": "MXN",
            "ZA": "ZAR", "CL": "CLP", "CO": "COP", "PE": "PEN", "PL": "PLN",
            "HU": "HUF", "CZ": "CZK", "TR": "TRY", "RU": "RUB", "IL": "ILS"}

# alias -> (source, code/flow, key, description)
MONTHLY = {
    "idr_usd":     ("bis", "WS_XRU", "M.ID.IDR.A", "IDR per USD, monthly average"),
    "bi_rate":     ("bis", "WS_CBPOL", "M.ID", "BI policy rate, % end of month (2016-08 instrument break)"),
    "cpi":         ("bis", "WS_LONG_CPI", "M.ID.628", "Indonesia CPI index, not SA"),
    "ctot":        ("imf", "IMF.RES,CTOT,5.0.1", "IDN.CEMPI_CTOTXM_GDP.R_RW_IX.M",
                    "Indonesia commodity net-export price index, Jun 2012=100"),
    "fxi_proxy":   ("imf", "IMF.STA,WPFXI,1.0.2", "IDN.FXI_BROAD_PROXY_USD.M",
                    "IMF FX intervention proxy (Adler et al.), USD mn"),
    "reserves":    ("fred", "TRESEGIDM052N", None, "Indonesia reserves excl. gold, USD mn"),
    "imports":     ("fred", "XTIMVA01IDM667S", None, "Indonesia imports of goods, USD, SA (OECD MEI)"),
    "us2y":        ("fred", "GS2", None, "US 2-year Treasury yield, % monthly average"),
    "us1y":        ("fred", "GS1", None, "US 1-year Treasury yield, % monthly average"),
    "ffr":         ("fred", "FEDFUNDS", None, "Effective federal funds rate, %"),
    "us_ip":       ("fred", "INDPRO", None, "US industrial production index, SA"),
    "us_cpi":      ("fred", "CPIAUCSL", None, "US CPI, SA"),
    "brent":       ("fred", "POILBREUSDM", None, "Brent crude, USD per barrel (IMF)"),
    "usd_broad":   ("fred", "TWEXBGSMTH", None, "Nominal broad USD index, monthly"),
}
DAILY_FRED = {
    "vix":         ("VIXCLS", "CBOE VIX, daily close"),
    "us2y_d":      ("DGS2", "US 2-year Treasury yield, daily"),
    "usd_broad_d": ("DTWEXBGS", "Nominal broad USD index, daily"),
}


def _get(url: str, accept: str | None = None, tries: int = 4) -> bytes:
    headers = {"User-Agent": "macro-research-client/1.0"}
    if accept:
        headers["Accept"] = accept
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=180) as r:
                return r.read()
        except Exception as exc:  # network hiccup: retry with backoff
            if i == tries - 1:
                raise RuntimeError(f"download failed: {url}: {exc}") from exc
            time.sleep(2 ** (i + 1))
    raise AssertionError("unreachable")


def _period_to_ts(p: str) -> pd.Timestamp:
    p = str(p)
    if "-M" in p:
        y, m = p.split("-M")
        return pd.Timestamp(int(y), int(m), 1)
    return pd.Timestamp(p)


# --------------------------------------------------------------- downloads
def _save(name: str, url: str, refresh: bool, optional: bool = False, **kw) -> None:
    """Download url to STAGING/name unless it is already there (or refresh)."""
    path = STAGING / name
    if path.exists() and not refresh:
        print(f"  {name:<28} kept ({path.stat().st_size:,d} bytes)")
        return
    try:
        raw = _get(url, **kw)
    except RuntimeError as exc:
        if not optional:
            raise
        print(f"  {name:<28} NOT AVAILABLE ({exc.__cause__}); optional, skipped")
        return
    path.write_bytes(raw)
    print(f"  {name:<28} {len(raw):>11,d} bytes")


def download_all(refresh: bool) -> None:
    STAGING.mkdir(parents=True, exist_ok=True)
    for alias, (src, code, key, _) in MONTHLY.items():
        if src == "fred":
            _save(f"raw_{alias}.csv", FRED.format(code=code), refresh)
        elif src == "bis":
            _save(f"raw_{alias}.csv", BIS.format(flow=code, key=key, start="2004-01"), refresh)
        else:
            _save(f"raw_{alias}.csv", IMF.format(flow=code, key=key), refresh,
                  accept="application/vnd.sdmx.data+csv;version=1.0.0")
    for alias, (code, _) in DAILY_FRED.items():
        _save(f"raw_{alias}.csv", FRED.format(code=code), refresh)
    # daily FX, one request per currency (keeps each response small)
    for area, ccy in FX_AREAS.items():
        _save(f"raw_fx_daily_{area}.csv",
              BIS.format(flow="WS_XRU", key=f"D.{area}.{ccy}.A", start="2004-01-01"),
              refresh, optional=area != "ID", tries=2)
    # daily BI rate: only used to date BI decisions; the monthly series suffices
    _save("raw_bi_rate_daily.csv", BIS.format(flow="WS_CBPOL", key="D.ID", start="2004-01-01"),
          refresh, optional=True, tries=2)
    for f in ("shocks_fed_jk_m.csv", "shocks_fed_jk_t.csv"):
        _save(f"raw_{f}", JK.format(file=f), refresh)
    _save("raw_bauer_swanson.xlsx", BS, refresh)
    _save("raw_cds_bi_csis.html", CSIS_CDS, refresh)


# --------------------------------------------------------------- readers
def read_monthly(alias: str) -> pd.Series:
    src = MONTHLY[alias][0]
    df = pd.read_csv(STAGING / f"raw_{alias}.csv", na_values=["."])
    if src == "fred":
        s = pd.Series(df.iloc[:, 1].values, index=pd.to_datetime(df.iloc[:, 0]))
    else:
        if "SCALE" in df and df["SCALE"].dropna().nunique() > 1:
            raise ValueError(f"{alias}: mixed SCALE values {df['SCALE'].unique()}")
        s = pd.Series(df["OBS_VALUE"].values, index=df["TIME_PERIOD"].map(_period_to_ts))
    s = s.astype(float).sort_index().dropna()
    s.index = s.index.to_period("M").to_timestamp()
    if s.index.has_duplicates:
        raise ValueError(f"{alias}: duplicate months")
    return s.rename(alias)


def read_daily_fred(alias: str) -> pd.Series:
    df = pd.read_csv(STAGING / f"raw_{alias}.csv", na_values=["."])
    s = pd.Series(df.iloc[:, 1].values, index=pd.to_datetime(df.iloc[:, 0]), name=alias)
    return s.astype(float).dropna()


def read_fx_daily() -> pd.DataFrame:
    cols = {}
    for area in FX_AREAS:
        path = STAGING / f"raw_fx_daily_{area}.csv"
        df = pd.read_csv(path) if path.exists() else pd.DataFrame()
        if df.empty:
            print(f"  WARNING: no daily FX for {area}")
            continue
        ccy = df["CURRENCY"].unique()
        if len(ccy) != 1:
            raise ValueError(f"{area}: several currencies {ccy}")
        s = pd.Series(df["OBS_VALUE"].values, index=pd.to_datetime(df["TIME_PERIOD"]))
        cols[ccy[0]] = s.astype(float).sort_index()
    out = pd.DataFrame(cols)
    out.index.name = "date"
    return out


def read_cds_monthly() -> pd.Series:
    """BI 5Y CDS (bp, monthly), 2014 onward, from the CSIS registry page."""
    page = (STAGING / "raw_cds_bi_csis.html").read_bytes().decode("utf-8", errors="replace")
    first = page.find('{date:"2014-01-01"')
    end = page.find("],latest:", first)
    if first < 0 or end < 0:
        raise ValueError("CSIS page layout changed: CDS observation block not found")
    obs = re.findall(r'\{date:"(\d{4}-\d{2}-\d{2})",value:([-\d.eE]+)\}', page[first:end])
    s = pd.Series({pd.Timestamp(d): float(v) for d, v in obs}, name="cds_5y").sort_index()
    m = s.index.to_period("M")
    if m.has_duplicates or len(m) != len(pd.period_range(m.min(), m.max(), freq="M")):
        raise ValueError("CDS monthly series has gaps or duplicates")
    return s


def read_jk_monthly() -> pd.DataFrame:
    df = pd.read_csv(STAGING / "raw_shocks_fed_jk_m.csv")
    idx = pd.to_datetime(dict(year=df["year"], month=df["month"], day=1))
    out = df.drop(columns=["year", "month"]).set_index(idx)
    out.columns = ["jk_" + c.lower() for c in out.columns]
    full = pd.date_range(out.index.min(), out.index.max(), freq="MS")
    if len(full) != len(out):
        raise ValueError("JK monthly file has missing months")
    return out


def read_jk_events() -> pd.DataFrame:
    df = pd.read_csv(STAGING / "raw_shocks_fed_jk_t.csv")
    df["datetime_et"] = pd.to_datetime(df["start"])
    df = df.drop(columns="start").set_index("datetime_et")
    df.columns = ["jk_" + c.lower() for c in df.columns]
    return df


# minimal xlsx reader (stdlib only)
_NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
       "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships"}


def _col(ref: str) -> int:
    n = 0
    for ch in re.match(r"[A-Z]+", ref).group(0):
        n = n * 26 + ord(ch) - 64
    return n - 1


def read_xlsx_sheet(path: Path, sheet: str) -> list[list[str]]:
    z = zipfile.ZipFile(path)
    shared = []
    if "xl/sharedStrings.xml" in z.namelist():
        for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", _NS):
            shared.append("".join(t.text or "" for t in si.iter(f"{{{_NS['m']}}}t")))
    wb = ET.fromstring(z.read("xl/workbook.xml"))
    rels = {r.get("Id"): r.get("Target") for r in ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))}
    for sh in wb.find("m:sheets", _NS):
        if sh.get("name") != sheet:
            continue
        target = rels[sh.get(f"{{{_NS['r']}}}id")].lstrip("/")
        target = target if target.startswith("xl/") else "xl/" + target
        rows = []
        for row in ET.fromstring(z.read(target)).iter(f"{{{_NS['m']}}}row"):
            vals = {}
            for c in row.findall("m:c", _NS):
                v = c.find("m:v", _NS)
                if v is None:
                    continue
                vals[_col(c.get("r"))] = shared[int(v.text)] if c.get("t") == "s" else v.text
            if vals:
                rows.append([vals.get(i, "") for i in range(max(vals) + 1)])
        return rows
    raise KeyError(f"sheet {sheet!r} not in {path.name}")


def read_bauer_swanson_monthly() -> pd.DataFrame:
    rows = read_xlsx_sheet(STAGING / "raw_bauer_swanson.xlsx", "Monthly (update 2023)")
    head, body = rows[0], rows[1:]
    if head[:4] != ["Year", "Month", "MPS", "MPS_ORTH"]:
        raise ValueError(f"Bauer-Swanson monthly sheet layout changed: {head}")
    df = pd.DataFrame(body, columns=head)
    idx = pd.to_datetime(dict(year=df["Year"].astype(int), month=df["Month"].astype(int), day=1))
    out = df[["MPS", "MPS_ORTH"]].replace({"NA": np.nan, "NaN": np.nan}).astype(float).set_index(idx)
    out.columns = ["bs_mps", "bs_mps_orth"]
    return out


def read_bauer_swanson_events() -> pd.DataFrame:
    """Event-level Bauer-Swanson surprises (FOMC sheet), indexed by announcement date.

    Columns: time_et (as printed, e.g. "2:00pm"), unscheduled, bs_mps, bs_mps_orth.
    """
    rows = read_xlsx_sheet(STAGING / "raw_bauer_swanson.xlsx", "FOMC (update 2023)")
    head, body = rows[0], rows[1:]
    need = ["Date", "Time", "Unscheduled", "MPS", "MPS_ORTH"]
    if any(k not in head for k in need):
        raise ValueError(f"Bauer-Swanson FOMC sheet layout changed: {head}")
    df = pd.DataFrame([r + [""] * (len(head) - len(r)) for r in body], columns=head)
    idx = pd.Timestamp("1899-12-30") + pd.to_timedelta(df["Date"].astype(float).astype(int), unit="D")
    out = pd.DataFrame({
        "time_et": df["Time"].values,
        "unscheduled": df["Unscheduled"].astype(int).values,
        "bs_mps": df["MPS"].replace({"": np.nan, "NA": np.nan, "NaN": np.nan}).astype(float).values,
        "bs_mps_orth": df["MPS_ORTH"].replace({"": np.nan, "NA": np.nan, "NaN": np.nan}).astype(float).values,
    }, index=pd.DatetimeIndex(idx, name="date"))
    return out


# --------------------------------------------------------------- build
def build() -> None:
    cols = {a: read_monthly(a) for a in MONTHLY}
    for alias, s in cols.items():
        print(f"  {alias:<12} {s.index.min():%Y-%m} -> {s.index.max():%Y-%m}  ({len(s)})")

    fx = read_fx_daily()
    idr = fx["IDR"].dropna()
    cols["idr_usd_eop"] = idr.groupby(idr.index.to_period("M")).last().to_timestamp()
    vix = read_daily_fred("vix")
    cols["vix"] = vix.groupby(vix.index.to_period("M")).mean().to_timestamp()
    cds = read_cds_monthly()
    cols["cds_5y"] = cds
    print(f"  cds_5y       {cds.index.min():%Y-%m} -> {cds.index.max():%Y-%m}  (BI series only)")

    panel = pd.DataFrame(cols)
    jk = read_jk_monthly()
    bs = read_bauer_swanson_monthly()
    panel = panel.join(jk, how="left").join(bs, how="left")
    panel = panel[panel.index >= START]
    panel.index.name = "date"
    panel.to_csv(STAGING / "monthly_panel.csv")
    print(f"  JK shocks    {jk.index.min():%Y-%m} -> {jk.index.max():%Y-%m}; "
          f"Bauer-Swanson {bs.dropna().index.min():%Y-%m} -> {bs.dropna().index.max():%Y-%m}")

    fx.to_csv(STAGING / "fx_daily.csv")
    print(f"  fx_daily     {fx.shape[1]} currencies, {fx.index.min():%Y-%m-%d} -> {fx.index.max():%Y-%m-%d}")

    ev = read_jk_events()
    ev.to_csv(STAGING / "fomc_events.csv")
    print(f"  fomc_events  {len(ev)} announcements, {ev.index.min():%Y-%m-%d} -> {ev.index.max():%Y-%m-%d}")
    print(f"\nStaged files in {STAGING.relative_to(PROJECT_ROOT)}/")


def main() -> int:
    if "--build-only" not in sys.argv:
        print("Downloading raw files ...")
        download_all(refresh="--refresh" in sys.argv)
    print("\nBuilding staged panels ...")
    build()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
