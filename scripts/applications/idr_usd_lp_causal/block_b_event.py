"""
Block B: daily FOMC event study.

For each FOMC announcement (US date d, Jarocinski-Karadi event-level MP and
CBI shocks) the rupiah's change is measured from the BIS daily rate on date d
to the first daily rate on or after d+1. The BIS daily series ("average of
observations through period", six decimals) looks like a cross rate from
reference rates set during Asian or European hours, so the rate dated d is
taken to precede a 2 p.m. ET announcement on d and the rate dated d+1 to
follow it. A two-day window (d-1 to d+1) is the robustness check and the
default for peer currencies, whose recording times may differ. A placebo
window (d-1 to d, both rates before the announcement) checks the timing. Windows longer than ``max_gap_days`` calendar days (holiday
closures) are dropped, a rule fixed before estimation.

Writes outputs/b_event_idr.csv, outputs/b_event_peers.csv,
outputs/b_event_by_currency.csv and outputs/b_event_diag.json.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402

import common as C  # noqa: E402

MAX_GAP = {(0, 1): 4, (-1, 1): 5, (-1, 0): 4}


def window_change(s: pd.Series, d: pd.Timestamp, w: tuple[int, int]) -> tuple[float, int]:
    """100*dlog from the last fixing on/before d+w0 to the first on/after d+w1."""
    s = s.dropna()
    pre_idx = s.index[s.index <= d + pd.Timedelta(days=w[0])]
    post_idx = s.index[s.index >= d + pd.Timedelta(days=w[1])]
    if len(pre_idx) == 0 or len(post_idx) == 0:
        return np.nan, -1
    t0, t1 = pre_idx[-1], post_idx[0]
    return 100 * (np.log(s[t1]) - np.log(s[t0])), (t1 - t0).days


def event_table(fx: pd.DataFrame, ev: pd.DataFrame, ccys: list[str], w) -> pd.DataFrame:
    rows = []
    for ts, r in ev.iterrows():
        d = pd.Timestamp(ts.date())
        for c in ccys:
            ch, gap = window_change(fx[c], d, w)
            rows.append({"event": ts, "ccy": c, "dfx": ch, "gap_days": gap,
                         "mp": r["jk_mp_median"], "cbi": r["jk_cbi_median"],
                         "pc1": r["jk_pc1"], "sp500": r["jk_sp500"]})
    t = pd.DataFrame(rows)
    return t[(t.gap_days > 0) & (t.gap_days <= MAX_GAP[tuple(w)])].dropna(subset=["dfx"])


def ols(y, X, cov="HC1", groups=None):
    X = sm.add_constant(X)
    if cov == "cluster":
        return sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": groups})
    return sm.OLS(y, X).fit(cov_type=cov)


def coef_rows(res, names, spec, sample, n):
    out = []
    for k in names:
        out.append({"spec": spec, "sample": sample, "term": k, "coef": res.params[k],
                    "se": res.bse[k], "t": res.tvalues[k], "p": res.pvalues[k], "n": n,
                    "r2": res.rsquared})
    return out


def run(cfg: dict) -> dict:
    b, e = cfg["block_b"], cfg["block_e"]
    fx = C.fx_daily(cfg)
    ev = C.fomc_events(cfg).loc[b["start"]:]
    # standardise by event-level standard deviations over the sample
    sd = {"mp": ev["jk_mp_median"].std(), "cbi": ev["jk_cbi_median"].std(),
          "pc1": ev["jk_pc1"].std(), "sp500": ev["jk_sp500"].std()}

    rows = []
    idr_tabs = {}
    for w, label in [(tuple(b["window_idr"]), "one_day"), (tuple(b["window_robust"]), "two_day")]:
        t = event_table(fx, ev, ["IDR"], w)
        for k in sd:
            t[k + "_s"] = t[k] / sd[k]
        idr_tabs[label] = t
        r = ols(t["dfx"], t[["mp_s", "cbi_s"]])
        rows += coef_rows(r, ["mp_s", "cbi_s"], f"idr_{label}", "2006-2026", len(t))
        r = ols(t["dfx"], t[["pc1_s"]])
        rows += coef_rows(r, ["pc1_s"], f"idr_{label}_pc1", "2006-2026", len(t))
        # pre/post DNDF split of the rupiah's sensitivity (descriptive)
        for name, sub in [("pre_2018m11", t[t.event < "2018-11-01"]), ("post_2018m11", t[t.event >= "2018-11-01"])]:
            r = ols(sub["dfx"], sub[["mp_s", "cbi_s"]])
            rows += coef_rows(r, ["mp_s", "cbi_s"], f"idr_{label}", name, len(sub))
    # timing placebo: d-1 -> d daily rates, both before the announcement
    t = event_table(fx, ev, ["IDR"], (-1, 0))
    for k in ("mp", "cbi"):
        t[k + "_s"] = t[k] / sd[k]
    r = ols(t["dfx"], t[["mp_s", "cbi_s"]])
    rows += coef_rows(r, ["mp_s", "cbi_s"], "idr_placebo_pre_window", "2006-2026", len(t))
    # US 2-year yield on the announcement day (US close d-1 -> d, bp): scales the
    # overnight rupiah move to "per 25 bp of the US 2-year yield"
    d2 = pd.read_csv(C.staging(cfg) / "raw_us2y_d.csv", na_values=["."])
    us2y = pd.Series(d2.iloc[:, 1].values, index=pd.to_datetime(d2.iloc[:, 0])).astype(float).dropna()
    ur = []
    for ts, r in ev.iterrows():
        d = pd.Timestamp(ts.date())
        before, on = us2y[: d - pd.Timedelta(days=1)], us2y[d: d]
        if len(before) and len(on) and (d - before.index[-1]).days <= 4:
            ur.append({"dy_bp": 100 * (on.iloc[0] - before.iloc[-1]),
                       "mp_s": r["jk_mp_median"] / sd["mp"], "cbi_s": r["jk_cbi_median"] / sd["cbi"]})
    ur = pd.DataFrame(ur)
    r = ols(ur["dy_bp"], ur[["mp_s", "cbi_s"]])
    rows += coef_rows(r, ["mp_s", "cbi_s"], "us2y_event_bp", "2006-2026", len(ur))
    idr = pd.DataFrame(rows)

    # peers: two-day window, currency fixed effects, SEs clustered by event
    ccys = ["IDR"] + e["donors"]
    w = tuple(b["window_peers"])
    pt = event_table(fx, ev, ccys, w)
    for k in ("mp", "cbi"):
        pt[k + "_s"] = pt[k] / sd[k]
    pt["idr"] = (pt.ccy == "IDR").astype(float)
    pt["idr_mp"] = pt.idr * pt.mp_s
    pt["idr_cbi"] = pt.idr * pt.cbi_s
    fe = pd.get_dummies(pt.ccy, prefix="fe", drop_first=True, dtype=float)
    X = pd.concat([pt[["mp_s", "cbi_s", "idr_mp", "idr_cbi"]], fe], axis=1)
    r = ols(pt["dfx"], X, cov="cluster", groups=pt["event"].astype("int64"))
    peers = pd.DataFrame(coef_rows(r, ["mp_s", "cbi_s", "idr_mp", "idr_cbi"], "panel_two_day",
                                   "2006-2026", len(pt)))

    by = []
    for c in ccys:
        sub = pt[pt.ccy == c]
        r = ols(sub["dfx"], sub[["mp_s", "cbi_s"]])
        for k in ("mp_s", "cbi_s"):
            by.append({"ccy": c, "term": k, "coef": r.params[k], "se": r.bse[k], "n": len(sub)})
    by = pd.DataFrame(by)

    C.OUT.mkdir(parents=True, exist_ok=True)
    idr.to_csv(C.OUT / "b_event_idr.csv", index=False)
    peers.to_csv(C.OUT / "b_event_peers.csv", index=False)
    by.to_csv(C.OUT / "b_event_by_currency.csv", index=False)
    idr_tabs["one_day"].to_csv(C.OUT / "b_event_idr_events.csv", index=False)
    diag = {
        "n_events": int(len(ev)),
        "n_idr_one_day": int(len(idr_tabs["one_day"])),
        "n_idr_two_day": int(len(idr_tabs["two_day"])),
        "event_sd_bp": {k: 100 * float(v) for k, v in sd.items() if k in ("mp", "cbi", "pc1")},
        "event_sd_sp500_pct": float(sd["sp500"]),
        "dropped_long_windows_one_day": int(len(ev) - len(idr_tabs["one_day"])),
        "idr_sd_one_day_change_pct": float(idr_tabs["one_day"]["dfx"].std()),
    }
    C.write_json(C.OUT / "b_event_diag.json", diag)
    return diag


if __name__ == "__main__":
    import json
    cfg = C.load_config()
    print(json.dumps(run(cfg), indent=1, default=float))
    print(pd.read_csv(C.OUT / "b_event_idr.csv").round(3).to_string())
    print(pd.read_csv(C.OUT / "b_event_peers.csv").round(3).to_string())
    print(pd.read_csv(C.OUT / "b_event_by_currency.csv").pivot(index="ccy", columns="term", values="coef").round(3).to_string())
