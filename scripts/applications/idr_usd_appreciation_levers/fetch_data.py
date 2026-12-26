"""Download public inputs into data/staging/idr/st/ (gitignored) and build panels.

Sources: BIS bulk files (daily USD rates, broad real effective rates, policy rate), IMF
(commodity terms of trade; government debt, WEO via DataMapper), World Bank WDI,
Lane and Milesi-Ferretti External Wealth of Nations (Brookings), FRED (EFFR,
Brent), and Bank Indonesia's monthly CDS series from the CSIS registry.

Run: .venv/bin/python -I scripts/applications/idr_usd_appreciation_levers/fetch_data.py [--refresh]
"""
from __future__ import annotations

import json
import re
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CFG = yaml.safe_load((HERE / "config.yaml").read_text())
ST = ROOT / CFG["data"]["staging"]
FX = {"ID": "IDR", "IN": "INR", "PH": "PHP", "TH": "THB", "MY": "MYR", "KR": "KRW", "BR": "BRL",
      "MX": "MXN", "ZA": "ZAR", "PL": "PLN", "HU": "HUF", "CZ": "CZK", "IL": "ILS",
      "XM": "EUR", "JP": "JPY", "GB": "GBP", "CA": "CAD", "SE": "SEK", "CH": "CHF"}
ISO2 = dict(IDN="ID", IND="IN", PHL="PH", THA="TH", MYS="MY", KOR="KR", CHN="CN", BRA="BR", MEX="MX",
            ZAF="ZA", CHL="CL", COL="CO", PER="PE", POL="PL", HUN="HU", CZE="CZ", TUR="TR", RUS="RU", ISR="IL")
CSIS = ("https://index.csis.or.id/registry/"
            "domestic-indicators-indonesia-5-year-credit-default-swap-monthly-monthly")
EWN = "https://www.brookings.edu/wp-content/uploads/2026/11/EWN-dataset-October-23-2026.xlsx"
NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def get(name: str, url: str, refresh: bool, accept: str = "*/*") -> Path:
    path = ST / name
    if path.exists() and not refresh:
        return path
    for i in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "macro-research-client/1.0", "Accept": accept})
            path.write_bytes(urllib.request.urlopen(req, timeout=240).read())
            print(f"  {name:<28}{path.stat().st_size:>12,d}")
            return path
        except Exception as exc:
            if i == 3:
                raise RuntimeError(f"download failed: {url}: {exc}") from exc
            time.sleep(2 ** (i + 1))
    raise AssertionError


def bulk(flow: str, refresh: bool, **want) -> pd.DataFrame:
    """Rows of a BIS bulk file whose code columns are in the wanted sets."""
    z = zipfile.ZipFile(get(f"raw_{flow}.zip", f"https://data.bis.org/static/bulk/{flow}_csv_flat.zip", refresh))
    cols = [*want, "TIME_PERIOD", "OBS_VALUE"]
    keep = []
    for ch in pd.read_csv(z.open(z.namelist()[0]), chunksize=1_000_000, dtype=str, usecols=lambda c: c.split(":")[0] in cols):
        ch.columns = [c.split(":")[0] for c in ch.columns]
        ok = np.ones(len(ch), bool)
        for c, vals in want.items():
            ch[c] = ch[c].str.split(":", n=1).str[0]
            ok &= ch[c].isin(vals).to_numpy()
        keep.append(ch[ok])
    d = pd.concat(keep)
    d["v"] = pd.to_numeric(d.OBS_VALUE, errors="coerce")
    d["d"] = pd.to_datetime(d.TIME_PERIOD)
    return d.dropna(subset=["v"])


def sheet(path: Path, name: str) -> pd.DataFrame:
    """Read one worksheet with the standard library."""
    z = zipfile.ZipFile(path)
    shared = ["".join(t.text or "" for t in si.iter(f"{{{NS['m']}}}t"))
              for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", NS)]
    wb = ET.fromstring(z.read("xl/workbook.xml"))
    rid = next(s.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id")
               for s in wb.find("m:sheets", NS) if s.get("name") == name)
    rel = {r.get("Id"): r.get("Target") for r in ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))}
    rows = []
    for row in ET.fromstring(z.read("xl/" + rel[rid].removeprefix("/xl/"))).iter(f"{{{NS['m']}}}row"):
        out = {}
        for c in row.findall("m:c", NS):
            v = c.find("m:v", NS)
            if v is not None:
                out[re.match("[A-Z]+", c.get("r")).group()] = shared[int(v.text)] if c.get("t") == "s" else v.text
        rows.append(out)
    d = pd.DataFrame(rows[1:]).rename(columns=rows[0])
    return d


def read_cds(path: Path) -> pd.Series:
    """Bank Indonesia's monthly 5-year CDS spread, from the CSIS registry page."""
    page = path.read_bytes().decode("utf-8", errors="replace")
    a = page.find('{date:"2014-01-01"')
    z = page.find("],latest:", a)
    if a < 0 or z < 0:
        raise ValueError("CSIS page layout changed: CDS block not found")
    obs = re.findall(r'\{date:"(\d{4}-\d{2}-\d{2})",value:([-\d.eE]+)\}', page[a:z])
    s = pd.Series({pd.Timestamp(d): float(v) for d, v in obs}).sort_index()
    if s.index.to_period("M").has_duplicates:
        raise ValueError("CDS: duplicate months")
    return s


def main() -> None:
    refresh = "--refresh" in sys.argv
    ST.mkdir(parents=True, exist_ok=True)
    x = bulk("WS_XRU", refresh, FREQ={"D"}, REF_AREA=set(FX), CURRENCY=set(FX.values()), COLLECTION={"A"})
    x = x[[FX[a] == c for a, c in zip(x.REF_AREA, x.CURRENCY)]]
    fx = x.pivot(index="d", columns="CURRENCY", values="v")[list(FX.values())].loc["2009":CFG["data"]["end"]]
    fx = fx[fx.index.dayofweek < 5].dropna(subset=["EUR", "IDR"])
    fx.to_csv(ST / "fx_daily.csv", index_label="date")
    miss = fx.isna().sum()

    rate = bulk("WS_CBPOL", refresh, FREQ={"D"}, REF_AREA={"ID"}).set_index("d").v.sort_index()
    fred = {}
    for a, code in {"effr": "DFF", "brent": "DCOILBRENTEU"}.items():
        d = pd.read_csv(get(f"raw_{a}.csv", f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={code}", refresh), na_values=["."])
        fred[a] = pd.Series(d.iloc[:, 1].to_numpy(float), index=pd.to_datetime(d.iloc[:, 0])).dropna()

    codes = CFG["block_c"]["countries"]
    ct = _ctot(codes, refresh)
    ctm = ct.pivot(index="date", columns="iso", values="v").sort_index()

    e = bulk("WS_EER", refresh, FREQ={"M"}, EER_TYPE={"R"}, EER_BASKET={"B"}, REF_AREA=set(ISO2.values()))
    reer = e.pivot(index="d", columns="REF_AREA", values="v")
    reer = reer.rename(columns={v: k for k, v in ISO2.items()})[codes]
    reer.to_csv(ST / "reer_monthly.csv", index_label="date")

    wdi = {}
    for a, code in {"gdppc": "NY.GDP.PCAP.PP.KD", "open": "NE.TRD.GNFS.ZS"}.items():
        p = get(f"raw_wdi_{a}.json", f"https://api.worldbank.org/v2/country/{';'.join(codes)}/indicator/{code}?format=json&per_page=2000&date=1995:2025", refresh)
        wdi[a] = {(r["countryiso3code"], int(r["date"])): r["value"] for r in json.loads(p.read_text())[1]}
    debt = json.loads(get("raw_debt.json", "https://www.imf.org/external/datamapper/api/v1/GGXWDG_NGDP/" + "/".join(codes), refresh).read_text())
    debt = debt["values"]["GGXWDG_NGDP"]
    w = sheet(get("raw_ewn.xlsx", EWN, refresh), "Dataset")
    w.columns = [str(c).strip() for c in w.columns]
    ncol = "net IIP / GDP domestic currency"
    names = {"IDN": "Indonesia", "IND": "India", "PHL": "Philippines", "THA": "Thailand", "MYS": "Malaysia", "KOR": "Korea",
             "CHN": "China", "BRA": "Brazil", "MEX": "Mexico", "ZAF": "South Africa", "CHL": "Chile", "COL": "Colombia",
             "PER": "Peru", "POL": "Poland", "HUN": "Hungary", "CZE": "Czech", "TUR": "T.rkiye|Turkey", "RUS": "Russia", "ISR": "Israel"}
    nfa = {}
    for iso, pat in names.items():
        sub = w[w.country.astype(str).str.match(pat)]
        if iso == "CHN":
            sub = sub[~sub.country.str.contains("Hong|Maca|Taiwan")]
        if sub.country.nunique() != 1:
            raise ValueError(f"EWN name match for {iso}: {sub.country.unique()}")
        v = pd.to_numeric(sub[ncol], errors="coerce")
        nfa.update({(iso, int(float(y))): 100 * x for y, x in zip(sub.date, v) if np.isfinite(x)})
    y_reer = reer.groupby(reer.index.year).mean()
    y_ct = ctm.groupby(pd.to_datetime(ctm.index).year).mean()
    rows = []
    for iso in codes:
        for y in range(1998, 2026):
            rows.append(dict(iso=iso, year=y, reer=100 * np.log(y_reer[iso].get(y, np.nan)), ctot=100 * np.log(y_ct[iso].get(y, np.nan)),
                             prod=100 * np.log(wdi["gdppc"].get((iso, y)) or np.nan), nfa=nfa.get((iso, y), np.nan),
                             debt=debt.get(iso, {}).get(str(y), np.nan), open=wdi["open"].get((iso, y)) or np.nan))
    ann = pd.DataFrame(rows)
    ann.to_csv(ST / "annual.csv", index=False)

    cds = read_cds(get("raw_cds_bi_csis.html", CSIS, refresh))
    m = pd.DataFrame({"idr": fx.IDR.resample("MS").last(), "cds": cds, "bi_rate": rate.resample("MS").last(),
                      "effr": fred["effr"].resample("MS").last(), "brent": fred["brent"].resample("MS").last(),
                      "ctot": ctm["IDN"]}).loc["2010":CFG["data"]["end"]]
    m.to_csv(ST / "monthly.csv", index_label="date")
    chk = {"fx_first": str(fx.index[0].date()), "fx_last": str(fx.index[-1].date()), "fx_rows": len(fx), "fx_missing": miss[miss > 0].to_dict(),
           "reer_last": str(reer.index[-1].date()), "annual_missing_2000_2025": ann[ann.year >= 2000].isna().sum().to_dict(),
           "missing_rows": ann[(ann.year >= 1999) & ann.isna().any(axis=1)][["iso", "year"]].astype(str).agg("-".join, axis=1).tolist(),
           "monthly_last": {c: str(m[c].last_valid_index().date()) for c in m}}
    (ST / "checks.json").write_text(json.dumps(chk, indent=1))
    print(json.dumps(chk, indent=1))


def _ctot(codes, refresh):
    out = []
    for iso in codes:
        p = get(f"raw_ctot_{iso}.csv", "https://api.imf.org/external/sdmx/2.1/data/IMF.RES,CTOT,5.0.1/"
                f"{iso}.CEMPI_CTOTXM_GDP.R_RW_IX.M?startPeriod=1998", refresh, "application/vnd.sdmx.data+csv;version=1.0.0")
        d = pd.read_csv(p)
        out += [(iso, pd.Timestamp(t.replace("-M", "-") + "-01"), v) for t, v in zip(d.TIME_PERIOD, d.OBS_VALUE)]
    return pd.DataFrame(out, columns=["iso", "date", "v"])


if __name__ == "__main__":
    main()
