"""
Block B: daily FOMC event study.

The BIS daily rupiah series (US dollars, "average of observations through
period") is compiled from the ECB euro reference rates from 1999: the rupiah
per euro and the dollar per euro, both set at the ECB's daily concertation in
Frankfurt (13:15 GMT in the BIS documentation, "around 14:10 CET" in the
ECB's current framework). Its calendar is the TARGET calendar (no rate on
weekends, 25-26 December, 1 January, Good Friday, Easter Monday or 1 May).
Each daily observation is therefore a fixing at a known time, and the event
windows are built from times, not dates:

* the release time is the Jarocinski-Karadi announcement time (US Eastern);
* each fixing is placed at 14:15 Frankfurt local time (the later of the two
  documented times; a fixing at or before the release counts as pre-release);
* the event window runs from the last fixing at or before the release to the
  first fixing after it, so a Sunday release (9 May 2010, 15 March 2020)
  gets the Friday-to-Monday change;
* the placebo window runs between the two fixings before that, both strictly
  earlier than the release window, so no return enters both windows;
* the two-day window runs from the placebo's first fixing to the post fixing.

A restricted sample keeps releases on the same Frankfurt date as the pre
fixing, at or after 14:30 local time, whose pre and post fixings are on
consecutive weekdays. Windows longer than ``max_gap_days`` calendar days are
dropped (a rule fixed before estimation).

Robustness checks on the rupiah equation: a same-sample comparison with the
Bauer-Swanson (2023) surprises on the announcement dates common to both sets
(through December 2023), and the post-2018 minus pre-2018 difference in the
policy-shock coefficient from an interacted regression.

Peers. The ECB-sourced peers share the rupiah's fixing times, so they get the
same release-time windows; this is the main peer comparison. A second panel
of all sixteen donor currencies (some compiled from national central banks at
other times of day) uses a two-calendar-day window around the US date.

Writes outputs/b_event_idr.csv, outputs/b_event_peers.csv,
outputs/b_event_by_currency.csv, outputs/b_event_idr_events.csv and
outputs/b_event_diag.json.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402

import common as C  # noqa: E402
from fetch_data import read_bauer_swanson_events  # noqa: E402

ET, FRA = "America/New_York", "Europe/Berlin"
MAX_GAP_TWO_DAY = 5          # date-based two-day panel (peers with other recording times)


# ----------------------------------------------------------------- windows
def fixing_times(index: pd.DatetimeIndex, hhmm: str) -> pd.DatetimeIndex:
    """UTC time of each daily fixing, set at ``hhmm`` Frankfurt local time."""
    h, m = (int(x) for x in hhmm.split(":"))
    return (index + pd.Timedelta(hours=h, minutes=m)).tz_localize(FRA).tz_convert("UTC")


def release_utc(ts: pd.Timestamp) -> pd.Timestamp:
    return ts.tz_localize(ET).tz_convert("UTC")


def fixing_windows(s: pd.Series, ft: pd.DatetimeIndex, rel: pd.Timestamp) -> dict | None:
    """Pre/post/placebo fixings around one release (s without NaN, ft its fixing times)."""
    k = int(ft.searchsorted(rel, side="right")) - 1        # last fixing at or before the release
    if k < 1 or k + 1 >= len(s):
        return None
    v = np.log(s.to_numpy())
    d = s.index
    return {
        "placebo_date": d[k - 1], "pre_date": d[k], "post_date": d[k + 1],
        "dfx": 100 * (v[k + 1] - v[k]),
        "dfx_placebo": 100 * (v[k] - v[k - 1]),
        "dfx_two_day": 100 * (v[k + 1] - v[k - 1]),
        "gap_days": (d[k + 1] - d[k]).days,
        "gap_placebo_days": (d[k] - d[k - 1]).days,
        "minutes_after_pre_fixing": (rel - ft[k]).total_seconds() / 60,
    }


def window_change(s: pd.Series, d: pd.Timestamp, w: tuple[int, int]) -> tuple[float, int]:
    """Date-based change: 100*dlog from the last rate on/before d+w0 to the first on/after d+w1."""
    s = s.dropna()
    pre_idx = s.index[s.index <= d + pd.Timedelta(days=w[0])]
    post_idx = s.index[s.index >= d + pd.Timedelta(days=w[1])]
    if len(pre_idx) == 0 or len(post_idx) == 0:
        return np.nan, -1
    t0, t1 = pre_idx[-1], post_idx[0]
    return 100 * (np.log(s[t1]) - np.log(s[t0])), (t1 - t0).days


def fixing_table(fx: pd.DataFrame, ev: pd.DataFrame, ccys: list[str], b: dict) -> pd.DataFrame:
    """One row per (event, currency) with release-time windows."""
    after = pd.Timedelta(b["restricted_after_frankfurt"] + ":00")
    rows = []
    for c in ccys:
        s = fx[c].dropna()
        ft = fixing_times(s.index, b["fixing_time_frankfurt"])
        for ts, r in ev.iterrows():
            rel = release_utc(ts)
            w = fixing_windows(s, ft, rel)
            if w is None:
                continue
            rel_fra = rel.tz_convert(FRA)
            same_day = rel_fra.normalize().tz_localize(None) == w["pre_date"]
            consecutive = int(np.busday_count(w["pre_date"].date(), w["post_date"].date())) == 1
            rows.append({
                "event": ts, "ccy": c, **w,
                "release_frankfurt": rel_fra.strftime("%Y-%m-%d %H:%M"),
                "restricted": bool(same_day and (rel_fra - rel_fra.normalize()) >= after and consecutive),
                "mp": r["jk_mp_median"], "cbi": r["jk_cbi_median"],
                "pc1": r["jk_pc1"], "sp500": r["jk_sp500"],
            })
    t = pd.DataFrame(rows)
    keep = (t.gap_days <= b["max_gap_days"]) & (t.gap_placebo_days <= b["max_gap_days"])
    return t[keep].reset_index(drop=True)


def two_day_table(fx: pd.DataFrame, ev: pd.DataFrame, ccys: list[str], w) -> pd.DataFrame:
    rows = []
    for ts, r in ev.iterrows():
        d = pd.Timestamp(ts.date())
        for c in ccys:
            ch, gap = window_change(fx[c], d, w)
            rows.append({"event": ts, "ccy": c, "dfx": ch, "gap_days": gap,
                         "mp": r["jk_mp_median"], "cbi": r["jk_cbi_median"]})
    t = pd.DataFrame(rows)
    return t[(t.gap_days > 0) & (t.gap_days <= MAX_GAP_TWO_DAY)].dropna(subset=["dfx"])


# ------------------------------------------------------------- regressions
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


def panel(pt: pd.DataFrame, spec: str) -> list[dict]:
    """Pooled currencies with currency fixed effects, SEs clustered by event."""
    pt = pt.copy()
    pt["idr"] = (pt.ccy == "IDR").astype(float)
    pt["idr_mp"] = pt.idr * pt.mp_s
    pt["idr_cbi"] = pt.idr * pt.cbi_s
    fe = pd.get_dummies(pt.ccy, prefix="fe", drop_first=True, dtype=float)
    X = pd.concat([pt[["mp_s", "cbi_s", "idr_mp", "idr_cbi"]], fe], axis=1)
    r = ols(pt["dfx"], X, cov="cluster", groups=pt["event"].astype("int64"))
    return coef_rows(r, ["mp_s", "cbi_s", "idr_mp", "idr_cbi"], spec, "2006-2026", len(pt))


# --------------------------------------------------------------------- run
def run(cfg: dict) -> dict:
    b, e = cfg["block_b"], cfg["block_e"]
    fx = C.fx_daily(cfg)
    ev = C.fomc_events(cfg).loc[b["start"]:]
    # standardise by event-level standard deviations over the sample
    sd = {"mp": ev["jk_mp_median"].std(), "cbi": ev["jk_cbi_median"].std(),
          "pc1": ev["jk_pc1"].std(), "sp500": ev["jk_sp500"].std()}

    def stdz(t):
        for k in sd:
            if k in t:
                t[k + "_s"] = t[k] / sd[k]
        return t

    t = stdz(fixing_table(fx, ev, ["IDR"], b))
    rows = []
    r = ols(t["dfx"], t[["mp_s", "cbi_s"]])
    rows += coef_rows(r, ["mp_s", "cbi_s"], "idr_one_day", "2006-2026", len(t))
    r = ols(t["dfx"], t[["pc1_s"]])
    rows += coef_rows(r, ["pc1_s"], "idr_one_day_pc1", "2006-2026", len(t))
    r = ols(t["dfx_two_day"], t[["mp_s", "cbi_s"]])
    rows += coef_rows(r, ["mp_s", "cbi_s"], "idr_two_day", "2006-2026", len(t))
    r = ols(t["dfx_placebo"], t[["mp_s", "cbi_s"]])
    rows += coef_rows(r, ["mp_s", "cbi_s"], "idr_placebo_pre_window", "2006-2026", len(t))
    tr = t[t.restricted]
    r = ols(tr["dfx"], tr[["mp_s", "cbi_s"]])
    rows += coef_rows(r, ["mp_s", "cbi_s"], "idr_one_day", "restricted", len(tr))
    r = ols(tr["dfx_placebo"], tr[["mp_s", "cbi_s"]])
    rows += coef_rows(r, ["mp_s", "cbi_s"], "idr_placebo_pre_window", "restricted", len(tr))

    # before/after the DNDF launch: split regressions and the interacted difference
    post = (t.event >= "2018-11-01").astype(float)
    for name, sub in [("pre_2018m11", t[post == 0]), ("post_2018m11", t[post == 1])]:
        r = ols(sub["dfx"], sub[["mp_s", "cbi_s"]])
        rows += coef_rows(r, ["mp_s", "cbi_s"], "idr_one_day", name, len(sub))
    Xi = pd.DataFrame({"mp_s": t.mp_s, "cbi_s": t.cbi_s, "post": post,
                       "post_mp": post * t.mp_s, "post_cbi": post * t.cbi_s})
    r = ols(t["dfx"], Xi)
    rows += coef_rows(r, ["post_mp", "post_cbi"], "idr_post_minus_pre", "2006-2026", len(t))

    # same-sample Bauer-Swanson check: announcement dates in both sets (to Dec 2023)
    bsev = read_bauer_swanson_events()
    t["date"] = t.event.dt.normalize()
    tb = t.merge(bsev[["bs_mps", "bs_mps_orth"]], left_on="date", right_index=True, how="inner")
    tb = tb.dropna(subset=["bs_mps_orth"]).reset_index(drop=True)
    sd_c = {k: tb[k].std() for k in ("mp", "cbi", "bs_mps", "bs_mps_orth")}
    for k, v in sd_c.items():
        tb[k + "_c"] = tb[k] / v
    r = ols(tb["dfx"], tb[["bs_mps_orth_c"]])
    rows += coef_rows(r, ["bs_mps_orth_c"], "idr_bs_common", "common_2006_2023", len(tb))
    r = ols(tb["dfx"], tb[["bs_mps_c"]])
    rows += coef_rows(r, ["bs_mps_c"], "idr_bs_mps_common", "common_2006_2023", len(tb))
    r = ols(tb["dfx"], tb[["mp_c", "cbi_c"]])
    rows += coef_rows(r, ["mp_c", "cbi_c"], "idr_jk_common", "common_2006_2023", len(tb))
    r = ols(tb["dfx_placebo"], tb[["bs_mps_orth_c"]])
    rows += coef_rows(r, ["bs_mps_orth_c"], "idr_bs_common_placebo", "common_2006_2023", len(tb))

    # US 2-year yield on the announcement day (US close d-1 -> d, bp): scales the
    # rupiah move to "per 25 bp of the US 2-year yield"
    d2 = pd.read_csv(C.staging(cfg) / "raw_us2y_d.csv", na_values=["."])
    us2y = pd.Series(d2.iloc[:, 1].values, index=pd.to_datetime(d2.iloc[:, 0])).astype(float).dropna()
    ur = []
    for ts, r_ in ev.iterrows():
        d = pd.Timestamp(ts.date())
        before, on = us2y[: d - pd.Timedelta(days=1)], us2y[d: d]
        if len(before) and len(on) and (d - before.index[-1]).days <= 4:
            ur.append({"dy_bp": 100 * (on.iloc[0] - before.iloc[-1]),
                       "mp_s": r_["jk_mp_median"] / sd["mp"], "cbi_s": r_["jk_cbi_median"] / sd["cbi"]})
    ur = pd.DataFrame(ur)
    r = ols(ur["dy_bp"], ur[["mp_s", "cbi_s"]])
    rows += coef_rows(r, ["mp_s", "cbi_s"], "us2y_event_bp", "2006-2026", len(ur))
    idr = pd.DataFrame(rows)

    # peers (1): ECB-sourced currencies, same release-time windows as the rupiah
    ecb = b["ecb_sourced"]
    pf = stdz(fixing_table(fx, ev, ecb, b))
    peers = panel(pf, "panel_fixing")
    # peers (2): all donors, two calendar days around the US date
    pt = stdz(two_day_table(fx, ev, ["IDR"] + e["donors"], tuple(b["window_peers"])))
    peers += panel(pt, "panel_two_day")
    peers = pd.DataFrame(peers)

    by = []
    for window, tab, ccys in [("fixing", pf, ecb), ("two_day", pt, ["IDR"] + e["donors"])]:
        for c in ccys:
            sub = tab[tab.ccy == c]
            r = ols(sub["dfx"], sub[["mp_s", "cbi_s"]])
            for k in ("mp_s", "cbi_s"):
                by.append({"window": window, "ccy": c, "term": k, "coef": r.params[k],
                           "se": r.bse[k], "n": len(sub)})
    by = pd.DataFrame(by)

    C.OUT.mkdir(parents=True, exist_ok=True)
    idr.to_csv(C.OUT / "b_event_idr.csv", index=False)
    peers.to_csv(C.OUT / "b_event_peers.csv", index=False)
    by.to_csv(C.OUT / "b_event_by_currency.csv", index=False)
    t.drop(columns="date").to_csv(C.OUT / "b_event_idr_events.csv", index=False)

    # timing check: is the classification the same with a 14:10 fixing?
    alt = fixing_table(fx, ev, ["IDR"], {**b, "fixing_time_frankfurt": "14:10"})
    same = len(alt) == len(t) and bool((alt.pre_date.values == t.pre_date.values).all())
    near = t.minutes_after_pre_fixing.abs() <= 15
    diag = {
        "n_events": int(len(ev)),
        "n_idr_one_day": int(len(t)),
        "n_idr_restricted": int(t.restricted.sum()),
        "n_bs_common": int(len(tb)),
        "bs_common_last": f"{tb.event.max():%Y-%m-%d}",
        "dropped_long_windows": int(len(ev) - len(t)),
        "max_gap_days": int(t.gap_days.max()),
        "n_pre_fixing_on_earlier_date": int((t.pre_date < t.event.dt.normalize()).sum()),
        "n_within_15min_of_fixing": int(near.sum()),
        "events_within_15min_of_fixing": t.loc[near, "release_frankfurt"].tolist(),
        "same_windows_with_1410_fixing": same,
        "event_sd_bp": {k: 100 * float(v) for k, v in sd.items() if k in ("mp", "cbi", "pc1")},
        "event_sd_sp500_pct": float(sd["sp500"]),
        "bs_common_sd_bp": {k: 100 * float(v) for k, v in sd_c.items()},
        "idr_sd_one_day_change_pct": float(t["dfx"].std()),
        "ecb_sourced": ecb,
        "n_panel_fixing": int(len(pf)),
        "n_panel_two_day": int(len(pt)),
    }
    C.write_json(C.OUT / "b_event_diag.json", diag)
    return diag


if __name__ == "__main__":
    import json
    cfg = C.load_config()
    print(json.dumps(run(cfg), indent=1, default=float))
    print(pd.read_csv(C.OUT / "b_event_idr.csv").round(3).to_string())
    print(pd.read_csv(C.OUT / "b_event_peers.csv").round(3).to_string())
    print(pd.read_csv(C.OUT / "b_event_by_currency.csv").pivot_table(
        index="ccy", columns=["window", "term"], values="coef").round(3).to_string())
