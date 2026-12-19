"""Block D: monthly Minnesota BVAR against the monthly random walk.

Target: 100 x log of the monthly-average USD/IDR (BIS), h = 1, 3, 6, 12, 24 months
after the origin month m. At the end of month m the market variables of month m
(rupiah, BI rate, US 2-year yield, VIX, DXY proxy) are known; CPI and reserves of
month m are not (usable from the first day of m+2). The BVAR is fitted on the
complete rows up to m-1 and the ragged edge is filled with a conditional forecast
(Banbura-Giannone-Lenza) that pins the month-m market variables.

Variants: bvar7 (pre-registered, conditional on month-m market data),
bvar7_uncond (same fit, month-m market data ignored: shows what the ragged edge
is worth), bvar5_market (exploratory: market variables only, fitted through m),
rw_eom (exploratory: the last ECB-time fixing of month m instead of the month-m
average; time averaging makes the average a stale random-walk forecast, Working 1960).

Outputs: d_forecasts.csv, d_eval.csv, d_eval_split.csv, d_diag.json.
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent))
import common as C  # noqa: E402
import lib  # noqa: E402

LOG100 = ("idr", "cpi", "reserves", "vix", "dxy")


def monthly_panel() -> pd.DataFrame:
    m = C.load_monthly()
    us = C.load_us()
    ecb = C.load_ecb()
    bi = C.load_bi()
    P = pd.DataFrame(index=m.index)
    P["idr"] = m["idr_avg"]
    P["bi_rate"] = bi.resample("MS").mean()
    P["cpi"] = m["cpi_id"]
    P["reserves"] = m["reserves"]
    P["us2y"] = m["us2y"]
    P["vix"] = us["vix"].resample("MS").mean()
    P["dxy"] = np.exp(ecb["log_dxy"]).resample("MS").mean()
    for c in LOG100:
        P[c] = 100 * np.log(P[c])
    mb = C.cfg()["monthly_bvar"]
    return P.loc[mb["sample_start"]:, mb["variables"]]


def fit(data: pd.DataFrame):
    mb = C.cfg()["monthly_bvar"]
    prior = lib.MinnesotaPrior(lambda_1=mb["prior"]["lambda"],
                               rw_deltas=[mb["prior"]["random_walk_mean"]] * data.shape[1])
    return lib.fit_minnesota_bvar(data, lags=mb["lags"], prior=prior)


def run() -> dict:
    mb = C.cfg()["monthly_bvar"]
    H = mb["horizons_months"]
    Hmax = max(H) + 1
    P = monthly_panel()
    mkt = mb["market_variables"]
    last_mkt = P[mkt].dropna().index.max()
    origins = P.loc[mb["first_origin"]:last_mkt].index
    eom = 100 * np.log(C.load_ecb()["IDR"]).resample("MS").last()
    rows, t0, unstable, mods = [], time.time(), 0, []
    macro = [v for v in P.columns if v not in mkt]
    for m in origins:
        prev = m - pd.offsets.MonthBegin(1)
        # usable at the end of month m: market data through m, macro data through m-1
        U = P.loc[:m].copy()
        U.loc[m, macro] = np.nan
        L = U.dropna().index.max()                       # last complete row (prev, or earlier if a release lags)
        D7 = U.loc[:L]
        if len(D7.dropna()) != len(D7):
            raise RuntimeError(f"gap inside the sample before {L.date()}")
        steps = (m.year - L.year) * 12 + m.month - L.month      # months to fill, >= 1
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            f7 = fit(D7)
            fill = U.loc[L:].iloc[1:]                     # months L+1..m, NaN where not yet released
            cond = {v: np.r_[fill[v].to_numpy(float), np.full(Hmax, np.nan)] for v in P.columns}
            cf = lib.conditional_forecast(f7, horizon=steps + Hmax, conditioning=cond)
            uf = lib.iterated_forecast(f7, horizon=steps + Hmax)
            f5 = fit(P.loc[:m, mkt].dropna())
            mf = lib.iterated_forecast(f5, horizon=Hmax - 1)
        unstable += int(not f7.stable())
        mods.append(lib.max_eigenvalue_modulus(f7.lag_matrices()))
        k7 = list(D7.columns).index("idr")
        k5 = mkt.index("idr")
        assert abs(cf.point[steps - 1, k7] - P.at[m, "idr"]) < 1e-8
        for h in H:
            tgt = m + pd.offsets.MonthBegin(h)
            rows.append(dict(origin=m, h=h, target=tgt, y=P["idr"].get(tgt, np.nan), rw=P.at[m, "idr"],
                             bvar7=cf.point[steps - 1 + h, k7], bvar7_uncond=uf.point[h, k7] if steps == 1 else np.nan,
                             bvar5_market=mf.point[h - 1, k5], rw_eom=eom[m], ragged_months=steps))
    F = pd.DataFrame(rows)
    F.to_csv(C.OUT / "d_forecasts.csv", index=False)
    E = F.dropna(subset=["y"])
    ev, sp = [], []
    periods = C.cfg()["evaluation"]["periods"]
    for h in H:
        x = E[E["h"] == h]
        lr = np.abs(x["y"] - x["rw"])
        for mname in ("rw", "bvar7", "bvar7_uncond", "bvar5_market", "rw_eom"):
            lm = np.abs(x["y"] - x[mname])
            dm = C.dm_test(lm.to_numpy(), lr.to_numpy(), h) if mname != "rw" else dict(p=np.nan, p_one=np.nan, stat=np.nan)
            ev.append(dict(h=h, model=mname, n=len(x), mae=lm.mean(), rel_mae=lm.mean() / lr.mean(),
                           bias=(x["y"] - x[mname]).mean(), dm_stat=dm["stat"], dm_p_one=dm["p_one"],
                           first_origin=str(x["origin"].min().date()), last_origin=str(x["origin"].max().date())))
            for g, (a, b) in periods.items():
                xs = x[(x["origin"] >= a) & (x["origin"] <= b)]
                if len(xs) < 6:
                    continue
                sp.append(dict(h=h, model=mname, period=g, n=len(xs),
                               rel_mae=np.abs(xs["y"] - xs[mname]).mean() / np.abs(xs["y"] - xs["rw"]).mean()))
    pd.DataFrame(ev).to_csv(C.OUT / "d_eval.csv", index=False)
    pd.DataFrame(sp).to_csv(C.OUT / "d_eval_split.csv", index=False)
    diag = {"n_origins": int(len(origins)), "first_origin": str(origins[0].date()),
            "last_origin": str(origins[-1].date()), "sample_start": str(P.index[0].date()),
            "unstable_fits": unstable, "max_modulus_quantiles": [round(float(q), 4) for q in np.quantile(mods, [0, .5, .9, 1])], "seconds": round(time.time() - t0, 1),
            "variables": list(P.columns), "log100": list(LOG100)}
    (C.OUT / "d_diag.json").write_text(json.dumps(diag, indent=1))
    return diag


if __name__ == "__main__":
    print(json.dumps(run(), indent=1))
