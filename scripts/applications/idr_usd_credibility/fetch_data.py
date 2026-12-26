"""Download public inputs into data/staging/idr/cr/ (gitignored) and build panels.

Sources: BIS bulk files (daily and monthly USD rates, policy rates, consumer prices,
broad real effective rates), IMF (central bank survey; commodity terms of trade;
government debt, revenue, balance and nominal GDP), World Bank (WDI, Worldwide
Governance Indicators), Yahoo Finance (Jakarta Composite), External Wealth of Nations (Brookings).

Run: .venv/bin/python -I scripts/applications/idr_usd_credibility/fetch_data.py [--refresh]
"""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CFG = yaml.safe_load((HERE / "config.yaml").read_text())
ST = ROOT / CFG["data"]["staging"]
_s = importlib.util.spec_from_file_location("st4", HERE.parent / "idr_usd_appreciation_levers" / "fetch_data.py")
F = importlib.util.module_from_spec(_s)      # downloader and file readers of the fourth study
_s.loader.exec_module(F)
F.ST = ST
ISO2 = F.ISO2
CUR = dict(IDN="IDR", IND="INR", PHL="PHP", THA="THB", MYS="MYR", KOR="KRW", CHN="CNY", BRA="BRL", MEX="MXN", ZAF="ZAR",
           CHL="CLP", COL="COP", PER="PEN", POL="PLN", HUN="HUF", CZE="CZK", TUR="TRY", RUS="RUB", ISR="ILS")
CBS = {"claims": "S121_A_ACO_S1311MIXED_CBS", "m0": "S121_L_MB_CBS"}
NAMES = {"IDN": "Indonesia", "IND": "India", "PHL": "Philippines", "THA": "Thailand", "MYS": "Malaysia", "KOR": "Korea",
         "CHN": "China", "BRA": "Brazil", "MEX": "Mexico", "ZAF": "South Africa", "CHL": "Chile", "COL": "Colombia",
         "PER": "Peru", "POL": "Poland", "HUN": "Hungary", "CZE": "Czech", "TUR": "T.rkiye|Turkey", "RUS": "Russia", "ISR": "Israel"}


def cbs(iso: str, var: str, refresh: bool) -> pd.Series:
    p = F.get(f"raw_cbs_{var}_{iso}.xml", f"https://api.imf.org/external/sdmx/2.1/data/IMF.STA,MFS_CBS/{iso}.{CBS[var]}.XDC.M?startPeriod=1999-01", refresh)
    s = p.read_text(errors="replace")
    scale = {float(x) for x in re.findall(r'\bSCALE="([^"]*)"', s)}
    out = {}
    for o in re.findall(r"<Obs ([^>]*)/?>", s):
        t, v = re.search(r'TIME_PERIOD="(\d{4})-M(\d+)"', o), re.search(r'OBS_VALUE="([^"]*)"', o)
        if t and v:
            out[pd.Timestamp(int(t[1]), int(t[2]), 1)] = float(v[1])
    return pd.Series(out, dtype=float).sort_index(), scale


def dm(code: str, codes: list, refresh: bool) -> dict:
    p = F.get(f"raw_dm_{code}.json", f"https://www.imf.org/external/datamapper/api/v1/{code}", refresh)
    return json.loads(p.read_text())["values"][code]


def wb(code: str, codes: list, refresh: bool) -> dict:
    p = F.get(f"raw_wb_{code}.json", f"https://api.worldbank.org/v2/country/{';'.join(codes)}/indicator/{code}?format=json&per_page=3000&date=1995:2025", refresh)
    return {(r["countryiso3code"], int(r["date"])): r["value"] for r in json.loads(p.read_text())[1] if r["value"] is not None}


def main() -> None:
    refresh = "--refresh" in sys.argv
    ST.mkdir(parents=True, exist_ok=True)
    codes = CFG["countries"]
    end = CFG["data"]["end"]
    rev = {v: k for k, v in ISO2.items()}
    big = [(f"raw_{f}.zip", f"https://data.bis.org/static/bulk/{f}_csv_flat.zip") for f in ("WS_XRU", "WS_CBPOL", "WS_LONG_CPI", "WS_EER")]
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(lambda a: F.get(*a, refresh), big))
        list(ex.map(lambda a: cbs(*a, refresh), [(i, v) for i in codes for v in CBS]))

    x = F.bulk("WS_XRU", False, FREQ={"D"}, REF_AREA=set(F.FX), CURRENCY=set(F.FX.values()), COLLECTION={"A"})
    x = x[[F.FX[a] == c for a, c in zip(x.REF_AREA, x.CURRENCY)]]
    fx = x.pivot(index="d", columns="CURRENCY", values="v")[list(F.FX.values())].loc["2009":end]
    fx[fx.index.dayofweek < 5].dropna(subset=["EUR", "IDR"]).to_csv(ST / "fx_daily.csv", index_label="date")

    m = F.bulk("WS_XRU", False, FREQ={"M"}, REF_AREA=set(rev), CURRENCY=set(CUR.values()), COLLECTION={"A"})
    m = m[[CUR[rev[a]] == c for a, c in zip(m.REF_AREA, m.CURRENCY)]]
    fxm = m.pivot(index="d", columns="REF_AREA", values="v").rename(columns=rev)
    r = F.bulk("WS_CBPOL", False, FREQ={"M"}, REF_AREA=set(rev)).pivot(index="d", columns="REF_AREA", values="v").rename(columns=rev)
    cpi = F.bulk("WS_LONG_CPI", False, FREQ={"M"}, REF_AREA=set(rev), UNIT_MEASURE={"771"}).pivot(index="d", columns="REF_AREA", values="v").rename(columns=rev)
    ngdp = {**wb("NY.GDP.MKTP.CN", codes, refresh)}
    rows = []
    idx = pd.date_range("1999-01-01", end, freq="MS")
    scales = {}
    for iso in codes:
        c, s1 = cbs(iso, "claims", False)
        b, s2 = cbs(iso, "m0", False)
        scales[iso] = sorted(s1 | s2)
        d = pd.DataFrame({"iso": iso, "fx": fxm[iso].reindex(idx), "rate": r[iso].reindex(idx) if iso in r else np.nan,
                          "infl": cpi[iso].reindex(idx) if iso in cpi else np.nan, "claims": c.reindex(idx), "m0": b.reindex(idx)}, index=idx)
        g = pd.Series({y: ngdp.get((iso, y), np.nan) for y in range(1998, 2026)})
        d["gdp"] = [g.get(t.year - 1, np.nan) for t in idx]          # previous year, known at the time
        rows.append(d)
    p = pd.concat(rows)
    p.to_csv(ST / "monthly_panel.csv", index_label="date")

    ct = F._ctot(codes, refresh).pivot(index="date", columns="iso", values="v").sort_index()
    e = F.bulk("WS_EER", False, FREQ={"M"}, EER_TYPE={"R"}, EER_BASKET={"B"}, REF_AREA=set(rev))
    reer = e.pivot(index="d", columns="REF_AREA", values="v").rename(columns=rev)[codes]
    reer.to_csv(ST / "reer_monthly.csv", index_label="date")
    gd, op = wb("NY.GDP.PCAP.PP.KD", codes, refresh), wb("NE.TRD.GNFS.ZS", codes, refresh)
    wgi = {k: wb(f"GOV_WGI_{k}.EST", codes, refresh) for k in ("GE", "RQ", "RL", "CC")}
    debt, revn, bal = (dm(c, codes, refresh) for c in ("GGXWDG_NGDP", "GGR_G01_GDP_PT", "GGXCNL_NGDP"))
    w = F.sheet(F.get("raw_ewn.xlsx", F.EWN, refresh), "Dataset")
    w.columns = [str(c).strip() for c in w.columns]
    nfa = {}
    for iso, pat in NAMES.items():
        sub = w[w.country.astype(str).str.match(pat)]
        if iso == "CHN":
            sub = sub[~sub.country.str.contains("Hong|Maca|Taiwan")]
        if sub.country.nunique() != 1:
            raise ValueError(f"EWN name match for {iso}: {sub.country.unique()}")
        v = pd.to_numeric(sub["net IIP / GDP domestic currency"], errors="coerce")
        nfa.update({(iso, int(float(y))): 100 * z for y, z in zip(sub.date, v) if np.isfinite(z)})
    yr, yc = reer.groupby(reer.index.year).mean(), ct.groupby(ct.index.year).mean()
    q = p.reset_index(names="date")
    dec = q[q.date.dt.month == 12].set_index(["iso", q.date[q.date.dt.month == 12].dt.year])
    A = []
    at = lambda s, i, y: s.get(i, {}).get(str(y), np.nan)
    for iso in codes:
        for y in range(1996, 2026):
            cl = dec.claims.get((iso, y), np.nan)
            A.append(dict(iso=iso, year=y, reer=100 * np.log(yr[iso].get(y, np.nan)), ctot=100 * np.log(yc[iso].get(y, np.nan)),
                          prod=100 * np.log(gd.get((iso, y)) or np.nan), nfa=nfa.get((iso, y), np.nan), debt=at(debt, iso, y), open=op.get((iso, y), np.nan),
                          **{k.lower(): v.get((iso, y), np.nan) for k, v in wgi.items()}, rev=at(revn, iso, y), bal=at(bal, iso, y),
                          claims=cl, ngdp=ngdp.get((iso, y), np.nan)))
    ann = pd.DataFrame(A)
    ann.to_csv(ST / "annual_raw.csv", index=False)
    chk = {"scales": scales, "fx_last": str(fx.index[-1].date()),
           "coverage": {v: {i: [str(z.index[z[v].notna()].min())[:7], str(z.index[z[v].notna()].max())[:7], int(z[v].notna().sum())] for i, z in p.groupby("iso")} for v in ("fx", "rate", "infl", "claims")},
           "annual_first_last": {v: {i: [int(z.year[z[v].notna()].min()) if z[v].notna().any() else None, int(z.year[z[v].notna()].max()) if z[v].notna().any() else None] for i, z in ann.groupby("iso")} for v in ("ge", "rev", "claims", "nfa")},
           "idn_claims_gdp": {int(y): round(100 * a / b, 2) for y, a, b in ann[ann.iso == "IDN"][["year", "claims", "ngdp"]].to_numpy() if a == a}}
    j = json.loads(F.get("raw_jkse.json", "https://query1.finance.yahoo.com/v8/finance/chart/%5EJKSE?period1=1230768000&period2=1798156800&interval=1d", refresh).read_text())["chart"]["result"][0]
    s = pd.Series(j["indicators"]["quote"][0]["close"], index=pd.to_datetime(j["timestamp"], unit="s").tz_localize("UTC").tz_convert("Asia/Jakarta").tz_localize(None).normalize(), dtype=float)
    s[~s.index.duplicated(keep="last")].dropna().loc[:end].rename("close").to_csv(ST / "jkse.csv", index_label="date")
    chk["jkse"] = [str(s.index[0].date()), str(s.index[-1].date()), int(s.notna().sum())]
    (ST / "checks.json").write_text(json.dumps(chk, indent=0))


if __name__ == "__main__":
    main()
