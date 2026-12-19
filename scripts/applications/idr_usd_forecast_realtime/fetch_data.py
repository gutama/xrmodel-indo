"""
Data recipe for the real-time USD/IDR forecasting study (two daily clocks).

Downloads public series into ``data/staging/idr/fc/`` (gitignored), copies the
user-supplied JISDOR files there once, and builds the staged panels:

  ecb_daily.csv      USD rates at the ECB concertation (BIS daily series, which
                     are the ECB reference rates): rupiah, seven Asian
                     currencies and the six DXY currencies, plus the derived
                     log DXY proxy and the Asian FX index
  jisdor_daily.csv   Bank Indonesia JISDOR, 20 May 2013 onward
  us_daily.csv       VIX, 2y and 10y Treasury yields, EFFR, Brent (FRED)
  bi_rate_daily.csv  BI policy rate by effective date (BIS), spliced and corrected
  monthly.csv        rupiah (monthly average, BIS), Indonesian and US CPI,
                     reserves, US 2y yield, monthly VIX
  fomc_events.csv    Jarocinski-Karadi shocks per FOMC announcement (time in ET)
  checks.json        validation of the JISDOR series and of the ECB-time data

Sources:
  * BIS SDMX v2 API (WS_XRU daily and monthly, WS_CBPOL daily, WS_LONG_CPI)
  * FRED public CSV endpoint (VIXCLS, DGS2, DGS10, DFF, DCOILBRENTEU,
    CPIAUCNS, TRESEGIDM052N, GS2)
  * Jarocinski-Karadi (2020) shocks, authors' update on GitHub
  * JISDOR: Bank Indonesia's "Informasi Kurs JISDOR" export (2013-2023,
    supplied by the user) and, for 2024-2026, the daily series reconstructed
    from BI's published USD transaction rates (mid of day d+1 = JISDOR of d),
    supplied by the user with its independent checks.

Run from the repository root:
    .venv/bin/python -I scripts/applications/idr_usd_forecast_realtime/fetch_data.py \\
        --jisdor-xlsx PATH --package-dir PATH      (first run: copies the user files)
    Raw files already staged are kept; --refresh downloads again, --build-only
    skips downloading.
"""

from __future__ import annotations

import json
import re
import shutil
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
STAGING = PROJECT_ROOT / "data" / "staging" / "idr" / "fc"

BIS = "https://stats.bis.org/api/v2/data/dataflow/BIS/{flow}/1.0/{key}?startPeriod={start}&format=csv"
FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={code}"
JK = "https://raw.githubusercontent.com/marekjarocinski/jkshocks_update_fed/main/{file}"

# BIS daily USD rates (domestic currency per US dollar) at the ECB concertation
FX_DAILY = {"ID": "IDR", "KR": "KRW", "IN": "INR", "CN": "CNY", "MY": "MYR",
            "PH": "PHP", "SG": "SGD", "TH": "THB",
            "XM": "EUR", "JP": "JPY", "GB": "GBP", "CA": "CAD", "SE": "SEK", "CH": "CHF"}
FRED_DAILY = {"vix": "VIXCLS", "ust2": "DGS2", "ust10": "DGS10", "effr": "DFF",
              "brent": "DCOILBRENTEU"}
FRED_MONTHLY = {"us_cpi": "CPIAUCNS", "reserves": "TRESEGIDM052N", "us2y": "GS2"}
BIS_OTHER = {
    "raw_idr_monthly.csv": ("WS_XRU", "M.ID.IDR.A", "1990-01"),
    "raw_cpi_id.csv": ("WS_LONG_CPI", "M.ID.628", "1990-01"),
    "raw_bi_rate_daily.csv": ("WS_CBPOL", "D.ID", "2004-01-01"),
}
USER_FILES = {  # staged name -> path inside the user's package
    "raw_jisdor_2024_2026.csv": "data/jisdor_daily.csv",
    "raw_jisdor_verification.csv": "data/jisdor_verification.csv",
    "raw_jisdor_independent_checks.csv": "data/raw/jisdor_independent_checks.csv",
    "raw_bi_policy_decisions_2024_2026.csv": "data/policy_decisions.csv",
}
JISDOR_XLSX = "raw_jisdor_bi_2013_2023.xlsx"


def _get(url: str, tries: int = 4) -> bytes:
    headers = {"User-Agent": "macro-research-client/1.0"}
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=180) as r:
                return r.read()
        except Exception as exc:  # network hiccup: retry with backoff
            if i == tries - 1:
                raise RuntimeError(f"download failed: {url}: {exc}") from exc
            time.sleep(2 ** (i + 1))
    raise AssertionError("unreachable")


def _save(name: str, url: str, refresh: bool) -> None:
    path = STAGING / name
    if path.exists() and not refresh:
        print(f"  {name:<36} kept ({path.stat().st_size:,d} bytes)")
        return
    raw = _get(url)
    path.write_bytes(raw)
    print(f"  {name:<36} {len(raw):>11,d} bytes")


def copy_user_files(xlsx: Path | None, package: Path | None) -> None:
    """Copy the user's JISDOR files into staging (once; never overwrite)."""
    if xlsx is not None and not (STAGING / JISDOR_XLSX).exists():
        shutil.copyfile(xlsx, STAGING / JISDOR_XLSX)
        print(f"  {JISDOR_XLSX:<36} copied from the user's upload")
    if package is not None:
        for name, rel in USER_FILES.items():
            if not (STAGING / name).exists():
                shutil.copyfile(package / rel, STAGING / name)
                print(f"  {name:<36} copied from the user's package")
    missing = [n for n in [JISDOR_XLSX, *USER_FILES] if not (STAGING / n).exists()]
    if missing:
        raise FileNotFoundError(f"user-supplied files not staged: {missing}; "
                                "run once with --jisdor-xlsx and --package-dir")


def download_all(refresh: bool) -> None:
    for area, ccy in FX_DAILY.items():
        _save(f"raw_fx_{ccy}.csv", BIS.format(flow="WS_XRU", key=f"D.{area}.{ccy}.A", start="2004-01-01"), refresh)
    for name, (flow, key, start) in BIS_OTHER.items():
        _save(name, BIS.format(flow=flow, key=key, start=start), refresh)
    for alias, code in {**FRED_DAILY, **FRED_MONTHLY}.items():
        _save(f"raw_fred_{alias}.csv", FRED.format(code=code), refresh)
    _save("raw_fomc_surprises_jk.csv", JK.format(file="source_data/fomc_surprises_jk.csv"), refresh)
    _save("raw_shocks_fed_jk_t.csv", JK.format(file="shocks_fed_jk_t.csv"), refresh)


# --------------------------------------------------------------- readers
def _bis_series(name: str, monthly: bool = False) -> pd.Series:
    df = pd.read_csv(STAGING / name)
    if "UNIT_MULT" in df and df["UNIT_MULT"].dropna().nunique() > 1:
        raise ValueError(f"{name}: mixed UNIT_MULT")
    idx = df["TIME_PERIOD"].astype(str)
    idx = pd.PeriodIndex(idx, freq="M").to_timestamp() if monthly else pd.to_datetime(idx)
    s = pd.Series(df["OBS_VALUE"].values, index=idx).astype(float).sort_index().dropna()
    if s.index.has_duplicates:
        raise ValueError(f"{name}: duplicate dates")
    return s


def _fred(alias: str) -> pd.Series:
    df = pd.read_csv(STAGING / f"raw_fred_{alias}.csv", na_values=["."])
    s = pd.Series(df.iloc[:, 1].values, index=pd.to_datetime(df.iloc[:, 0]), name=alias)
    return s.astype(float).dropna()


_NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
       "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships"}


def _col(ref: str) -> int:
    n = 0
    for ch in re.match(r"[A-Z]+", ref).group(0):
        n = n * 26 + ord(ch) - 64
    return n - 1


def read_xlsx_first_sheet(path: Path) -> list[list[str]]:
    """Minimal stdlib reader for the first worksheet (shared and inline strings)."""
    z = zipfile.ZipFile(path)
    shared = []
    if "xl/sharedStrings.xml" in z.namelist():
        for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", _NS):
            shared.append("".join(t.text or "" for t in si.iter(f"{{{_NS['m']}}}t")))
    wb = ET.fromstring(z.read("xl/workbook.xml"))
    rels = {r.get("Id"): r.get("Target") for r in ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))}
    sh = wb.find("m:sheets", _NS)[0]
    target = rels[sh.get(f"{{{_NS['r']}}}id")].lstrip("/")
    target = target if target.startswith("xl/") else "xl/" + target
    rows = []
    for row in ET.fromstring(z.read(target)).iter(f"{{{_NS['m']}}}row"):
        vals = {}
        for c in row.findall("m:c", _NS):
            v = c.find("m:v", _NS)
            if v is not None:
                vals[_col(c.get("r"))] = shared[int(v.text)] if c.get("t") == "s" else v.text
            elif c.find("m:is", _NS) is not None:
                vals[_col(c.get("r"))] = "".join(t.text or "" for t in c.find("m:is", _NS).iter(f"{{{_NS['m']}}}t"))
        if vals:
            rows.append([vals.get(i, "") for i in range(max(vals) + 1)])
    return rows


def read_jisdor() -> tuple[pd.Series, dict]:
    """JISDOR 2013-05-20 onward: BI export to 2023, reconstruction from 2024."""
    rows = read_xlsx_first_sheet(STAGING / JISDOR_XLSX)
    hi = next(i for i, r in enumerate(rows) if r[:3] == ["NO", "Tanggal", "Kurs"])
    recs = []
    for r in rows[hi + 1:]:
        if len(r) < 3 or not r[1]:
            continue
        d = pd.to_datetime(r[1].split(" ")[0], format="%m/%d/%Y")
        v = float(r[2].replace(".", "").replace(",", "."))   # Indonesian number format
        recs.append((d, v))
    a = pd.Series(dict(recs)).sort_index()
    if len(a) != len(recs):
        raise ValueError("JISDOR export: duplicate dates")
    b = pd.read_csv(STAGING / "raw_jisdor_2024_2026.csv", parse_dates=["date"]).set_index("date")["jisdor"]
    if a.index.max() >= b.index.min():
        raise ValueError("JISDOR export and 2024-2026 series overlap; reconcile before use")
    s = pd.concat([a, b]).rename("jisdor")
    s.index.name = "date"
    chk = pd.read_csv(STAGING / "raw_jisdor_independent_checks.csv", parse_dates=["date"])
    m = chk.set_index("date")["jisdor"].astype(float)
    common = m.index.intersection(s.index)
    info = {
        "n_bi_export": int(len(a)), "bi_export_first": str(a.index.min().date()),
        "bi_export_last": str(a.index.max().date()),
        "n_reconstructed": int(len(b)), "reconstructed_last": str(b.index.max().date()),
        "n_total": int(len(s)), "weekend_dates": int((s.index.dayofweek >= 5).sum()),
        "non_integer_values": int((s % 1 != 0).sum()),
        "independent_checks": int(len(m)), "independent_checks_matched": int((m[common] == s[common]).sum()),
        "boundary": {"last_export": [str(a.index[-1].date()), float(a.iloc[-1])],
                     "first_reconstructed": [str(b.index[0].date()), float(b.iloc[0])]},
    }
    return s, info


def build() -> None:
    checks: dict = {}
    fx = pd.DataFrame({ccy: _bis_series(f"raw_fx_{ccy}.csv") for ccy in FX_DAILY.values()})
    fx.index.name = "date"
    fx = fx[fx["IDR"].notna()]
    w = {"EUR": 0.576, "JPY": 0.136, "GBP": 0.119, "CAD": 0.091, "SEK": 0.042, "CHF": 0.036}
    lg = np.log(fx)
    fx["log_dxy"] = sum(wt * lg[c] for c, wt in w.items())          # + constant, irrelevant for changes
    asia = ["KRW", "INR", "CNY", "MYR", "PHP", "SGD", "THB"]
    fx["asia_dlog"] = lg[asia].diff().mean(axis=1, skipna=True)      # equal-weighted daily change
    fx["asia_index"] = fx["asia_dlog"].fillna(0.0).cumsum()
    fx.to_csv(STAGING / "ecb_daily.csv")
    checks["ecb_daily"] = {"first": str(fx.index.min().date()), "last": str(fx.index.max().date()),
                           "n": int(len(fx)), "missing_by_ccy": {c: int(fx[c].isna().sum()) for c in FX_DAILY.values()}}
    print(f"  ecb_daily     {fx.index.min():%Y-%m-%d} -> {fx.index.max():%Y-%m-%d} ({len(fx)})")

    jis, info = read_jisdor()
    both = pd.concat([np.log(jis), np.log(fx["IDR"])], axis=1, join="inner").dropna()
    gap = 100 * (both.iloc[:, 1] - both.iloc[:, 0])
    flag = gap[gap.abs() > 2.0]
    info.update({"same_day_ecb": int(len(both)), "gap_mean_pct": round(float(gap.mean()), 4),
                 "gap_sd_pct": round(float(gap.std()), 4),
                 "gap_above_2pct": {str(d.date()): round(float(v), 3) for d, v in flag.items()}})
    checks["jisdor"] = info
    jis.to_frame().to_csv(STAGING / "jisdor_daily.csv")
    print(f"  jisdor        {jis.index.min():%Y-%m-%d} -> {jis.index.max():%Y-%m-%d} ({len(jis)}); "
          f"checks {info['independent_checks_matched']}/{info['independent_checks']}; "
          f"|gap|>2%: {len(flag)}")

    us = pd.DataFrame({k: _fred(k) for k in FRED_DAILY})
    us.index.name = "date"
    us.to_csv(STAGING / "us_daily.csv")
    print(f"  us_daily      {us.index.min():%Y-%m-%d} -> {us.index.max():%Y-%m-%d}")

    bi = _bis_series("raw_bi_rate_daily.csv")
    bi[(bi.index >= "2014-11-25") & (bi.index <= "2014-11-28")] = 7.75
    bi_spliced = bi.where(bi.index >= "2016-08-19", bi - 1.25)
    pd.DataFrame({"bi_rate": bi, "bi_rate_spliced": bi_spliced}).rename_axis("date").to_csv(
        STAGING / "bi_rate_daily.csv")

    mon = pd.DataFrame({
        "idr_avg": _bis_series("raw_idr_monthly.csv", monthly=True),
        "cpi_id": _bis_series("raw_cpi_id.csv", monthly=True),
        **{k: _fred(k) for k in FRED_MONTHLY},
    })
    mon.index = mon.index.to_period("M").to_timestamp()
    mon = mon.groupby(level=0).last()
    mon.index.name = "month"
    mon.to_csv(STAGING / "monthly.csv")
    checks["monthly_last"] = {c: str(mon[c].dropna().index.max().date()) for c in mon}

    # Prediction uses raw event inputs. Ex-post shock estimates are for Block C only.
    ev = pd.read_csv(STAGING / "raw_shocks_fed_jk_t.csv")
    ev["datetime_et"] = pd.to_datetime(ev["start"])
    ev = ev.drop(columns="start").set_index("datetime_et")
    ev.columns = ["jk_" + c.lower() for c in ev.columns]
    ev.to_csv(STAGING / "fomc_events.csv")
    checks["fomc_last"] = str(ev.index.max())
    (STAGING / "checks.json").write_text(json.dumps(checks, indent=1))
    print(f"  fomc_events   {len(ev)} to {ev.index.max():%Y-%m-%d}; checks.json written")


def main(argv: list[str]) -> int:
    STAGING.mkdir(parents=True, exist_ok=True)
    def arg(flag):
        return Path(argv[argv.index(flag) + 1]) if flag in argv else None
    copy_user_files(arg("--jisdor-xlsx"), arg("--package-dir"))
    if "--build-only" not in argv:
        print("Downloading raw files ...")
        download_all(refresh="--refresh" in argv)
    print("\nBuilding staged panels ...")
    build()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
