"""Checks added after the first results (post hoc; the baseline is unchanged)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

import block_a_diagnosis as A
import block_b_measures as B
import block_c_anchor as K
import common as C


def regional():
    """Add India and the Philippines (the rupiah's closest movers in 2026) as a third factor."""
    R = C.fx().diff().iloc[1:]
    F = A.factors(R)
    st, en = A.A["beta_window"]
    g = np.polyfit(F.usd.loc[st:en], F.em.loc[st:en], 1)[0]
    Z = A.design(F, g)
    Z.insert(0, "const", 1.0)
    base = list(Z)
    Z = Z.dropna()
    R = R.loc[Z.index]
    p = R[["INR", "PHP"]].mean(axis=1)
    w = Z.loc[st:en]
    p = p.loc[Z.index]
    Z["pair"] = p - Z[base] @ np.linalg.lstsq(w, p.loc[st:en], rcond=None)[0]
    Z["pair_l1"] = Z.pair.shift(1)
    Z = Z.dropna()
    R = R.loc[Z.index]
    b = np.linalg.lstsq(Z.loc[st:en], R.IDR.loc[st:en], rcond=None)[0]
    X = Z.loc["2024":] * b
    for v in ("usd", "em", "pair"):
        X[v] += X.pop(f"{v}_l1")
    X["own"] = R.IDR.loc["2024":] - X[["usd", "em", "pair"]].sum(axis=1)
    out = X.groupby(X.index.year)[["usd", "em", "pair", "own"]].sum()
    out.loc["2024-26"] = out.sum()
    out["beta_pair"] = b[list(Z).index("pair")]
    out.to_csv(C.OUT / "d_regional.csv", index_label="span")
    c = R.loc["2024":, ["IDR", *C.CFG["data"]["donors"]]].sum()
    c.to_csv(C.OUT / "d_cum.csv", header=["change"], index_label="ccy")


def packages():
    """Package effects against all placebo dates, not only pressure-matched ones."""
    X = C.fx()[["IDR", *B.DON]].dropna()
    Y, ix = X.to_numpy(), X.index
    first = ix.searchsorted(pd.Timestamp("2023-07-14")) - 1
    lo = ix.searchsorted(pd.Timestamp(B.B["placebo_time"]["start"]))
    out = []
    for r in pd.read_csv(C.OUT / "b_packages.csv").itertuples():
        b0 = ix.searchsorted(pd.Timestamp(B.B["packages"][r.package]["first"])) - 1
        e = B.effect(Y, b0, [r.days])
        t = np.array([B.effect(Y, b, [r.days])["t"][0] for b in range(lo, first - r.days, 6)])
        s = e["sd"] * np.sqrt(r.days)
        p1, p2 = B.pvals(e["t"][0], t)
        out.append({"package": r.package, "after_last": r.after_last, "effect": e["sdid"][0], "p_app_all": p1, "p_two_all": p2,
                    "lo_all": e["sdid"][0] - s * np.quantile(t, .95), "hi_all": e["sdid"][0] - s * np.quantile(t, .05), "n": len(t)})
    pd.DataFrame(out).to_csv(C.OUT / "d_packages.csv", index=False)


def cuts():
    """The six BI rate cuts of September 2024 to September 2025, same estimator."""
    M = {f"cut{i}": {"date": d, "kind": "hike"} for i, d in enumerate(["2024-09-18", "2025-01-15", "2025-05-21", "2025-07-16", "2025-08-20", "2025-09-17"])}
    # stop each window before the next event of either kind, as in the baseline
    allm = {**M, **{k: {"date": m["date"], "kind": "other"} for k, m in B.B["measures"].items()}}
    r = B.run(C.fx(), allm, {})
    e = r["effects"]
    e["p_weaker"] = np.nan
    e.loc[e.measure.isin(list(M)), "p_weaker"] = 1 - e.p_app      # one-sided for depreciation
    e[e.measure.isin(list(M))].to_csv(C.OUT / "d_cuts.csv", index=False)
    r["pooled"][r["pooled"].group == "hikes"].assign(p_weaker=lambda x: 1 - x.p_app).to_csv(C.OUT / "d_cuts_pooled.csv", index=False)


def retention_dates():
    """The state-bank rule at each date the news could be placed, and the first run's event."""
    out = []
    for name, day in {"plan public": "2025-12-08", "enacted": "2026-01-14", "in force": "2026-02-26", "first run, PP 21": "2026-06-01"}.items():
        M = {k: dict(m) for k, m in B.B["measures"].items()}
        M["dhe_2026"]["date"] = day
        r = B.run(C.fx(), M, {})
        p = r["pooled"][(r["pooled"].group == "retention") & (r["pooled"].h == 5)].iloc[0]
        out.append(r["effects"].query("measure == 'dhe_2026'").assign(dating=name, pooled5=p.effect, pooled5_lo=p.lo, pooled5_hi=p.hi, pooled5_ptwo=p.p_two, holm_min=r["effects"].p_holm.min()))
    pd.concat(out).to_csv(C.OUT / "d_retention.csv", index=False)


def undervaluation():
    """How far does the 2025 gap depend on the model?"""
    d = K.load()
    m = pd.read_csv(C.ST / "reer_monthly.csv", parse_dates=["date"]).set_index("date")
    ch = 100 * np.log(m.iloc[-1] / m.loc[str(K.K["sample"][1])].mean())
    out = []

    def add(name, q, b):
        g = K.gaps(q, b)[(q.iso == "IDN").to_numpy()]
        now = ch.IDN - ch[q.iso.unique()].mean()
        out.append({"variant": name, "gap_2025": g[-1], "gap_latest": g[-1] + now, "sd_idn": g.std(), "rank": int((g < g[-1]).sum()) + 1, "n_years": len(g)})
    add("baseline", d, K.dols(d)[0])
    add("no fundamentals", d, np.zeros(5))
    add("pooled mean group", d, K.pmg(d, K.dols(d)[0])[0])
    q = d[d.year >= 2008]
    add("from 2008", q, K.dols(q)[0])
    q = d[~d.iso.isin(["TUR", "RUS", "CHN"])]
    add("without TUR, RUS, CHN", q, K.dols(q)[0])
    q = d[d.iso.isin(["IDN", "IND", "PHL", "THA", "MYS", "KOR", "CHN"])]
    add("Asia only", q, K.dols(q)[0])
    for v in K.XS:
        old, K.XS[:] = list(K.XS), [x for x in K.XS if x != v]
        add(f"drop {v}", d, K.dols(d)[0])
        K.XS[:] = old
    b = K.dols(K.load(1998), first=2000)
    add("1998-99 in differences", d, b[0])
    pd.DataFrame({"var": K.XS, "b": b[0], "se": b[1], "n": b[2]}).to_csv(C.OUT / "d_dols_early.csv", index=False)
    pd.DataFrame(out).to_csv(C.OUT / "d_gap.csv", index=False)
    t = d[d.iso == "IDN"].ctot.diff().std()
    json.dump({"ctot_annual_sd": float(t)}, open(C.OUT / "d_diag.json", "w"))


if __name__ == "__main__":
    regional()
    packages()
    cuts()
    retention_dates()
    undervaluation()
