"""Block C: two clocks for one currency (JISDOR vs the ECB fixing), 2013-2026.

C1  Variance split. For a JISDOR date t with an ECB fixing on the same date,
    u_t = e_t - j_t (Jakarta fixing to Frankfurt fixing) and
    v_{t+1} = j_{t+1} - e_t (Frankfurt to the next Jakarta fixing), so that
    j_{t+1} - j_t = u_t + v_{t+1}.
C2  Pass-through. j_{t+k} - j_t on u_t, k = 1..5 (Newey-West, k lags), and the
    ECB reversal test e_{t+1} - e_t on u_t, by pre-registered subperiod.
    Exploratory (not pre-registered): separate slopes for u_t > 0 and u_t < 0.
C3  Pre-fix nowcast of j_{t+1} at 08:30 WIB on t+1 (rolling OLS, 500 days):
    ECB gap, Asian FX and DXY proxy changes (ECB time), VIX and 10y changes
    (US close of t), lagged JISDOR change; variants raw gap and gap-only OLS.
C4  FOMC announcements on both clocks: change from the last fixing at or before
    the release to the first fixing after it, on the Jarocinski-Karadi shocks
    (event-level s.d. units), and catch-up over the next fixings.

Outputs: c_split.csv, c_passthrough.csv, c_nowcast_rows.csv, c_nowcast_eval.csv,
c_fomc_events.csv, c_fomc.csv, c_diag.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402


def ols_nw(y, X, L):
    """OLS with an intercept and Newey-West (Bartlett, L lags) standard errors."""
    y = np.asarray(y, float)
    X1 = np.c_[np.ones(len(y)), np.asarray(X, float)]
    b = np.linalg.lstsq(X1, y, rcond=None)[0]
    u = y - X1 @ b
    Xu = X1 * u[:, None]
    S = Xu.T @ Xu
    for k in range(1, L + 1):
        G = Xu[k:].T @ Xu[:-k]
        S += (1 - k / (L + 1)) * (G + G.T)
    Q = np.linalg.inv(X1.T @ X1)
    V = Q @ S @ Q
    return b, np.sqrt(np.diag(V)), 1 - u.var() / y.var(), len(y)


def subperiods():
    # Preserve the registered pooled DNDF comparison alongside the split.
    return {**C.cfg()["clocks"]["subperiods"],
            "dndf_morning": ["2018-11-01", "2021-04-04"],
            "dndf_extended": ["2021-04-05", "2026-03-31"]}


def pairs() -> pd.DataFrame:
    """JISDOR dates with same-date ECB fixing and the following fixings."""
    cc = C.cfg()["clocks"]
    j = np.log(C.load_jisdor())
    e = np.log(C.load_ecb()["IDR"])
    jd, ed = j.index, e.index
    rows = []
    for i, d in enumerate(jd[:-6]):
        if d not in e.index:
            continue
        k = e.index.get_loc(d)
        if k + 1 >= len(e):
            continue
        nxt_j = jd[i + 1]
        if (nxt_j - d).days > cc["max_gap_days"] or (ed[k + 1] - d).days > cc["max_gap_days"]:
            continue
        r = dict(date=d, j=j.iat[i], e=e.iat[k], j1=j.iat[i + 1], e1=e.iat[k + 1], jm1=j.iat[i - 1] if i else np.nan)
        for kk in range(1, 6):
            r[f"jc{kk}"] = j.iat[i + kk] - j.iat[i]
        rows.append(r)
    D = pd.DataFrame(rows).set_index("date")
    D["u"] = D["e"] - D["j"]
    D["v"] = D["j1"] - D["e"]
    D["dj"] = D["j1"] - D["j"]
    D["de"] = D["e1"] - D["e"]
    return D


def split_table(D: pd.DataFrame) -> pd.DataFrame:
    out = []
    groups = {"all": slice(None)}
    groups.update({k: slice(*v) for k, v in subperiods().items()})
    for y in range(D.index.year.min(), D.index.year.max() + 1):
        groups[str(y)] = slice(f"{y}-01-01", f"{y}-12-31")
    for g, sl in groups.items():
        x = D.loc[sl]
        if len(x) < 30:
            continue
        vd = x["dj"].var()
        out.append(dict(group=g, n=len(x), sd_dj=100 * np.sqrt(vd), sd_u=100 * x["u"].std(),
                        sd_v=100 * x["v"].std(), share_u=x["u"].var() / vd, share_v=x["v"].var() / vd,
                        share_cov=2 * np.cov(x["u"], x["v"])[0, 1] / vd, corr_uv=x[["u", "v"]].corr().iat[0, 1],
                        mean_abs_u=100 * x["u"].abs().mean()))
    return pd.DataFrame(out)


def passthrough(D: pd.DataFrame) -> pd.DataFrame:
    out = []
    groups = {"all": slice(None)}
    groups.update({k: slice(*v) for k, v in subperiods().items()})
    for g, sl in groups.items():
        x = D.loc[sl].dropna(subset=["u", "jc5", "de"])
        if len(x) < 60:
            continue
        for k in C.cfg()["clocks"]["passthrough_horizons"]:
            b, se, r2, n = ols_nw(x[f"jc{k}"], x[["u"]], k)
            out.append(dict(group=g, test=f"jisdor_cum_{k}", b=b[1], se=se[1], r2=r2, n=n))
        b, se, r2, n = ols_nw(x["de"], x[["u"]], 1)
        out.append(dict(group=g, test="ecb_reversal", b=b[1], se=se[1], r2=r2, n=n))
        # exploratory: asymmetric pass-through (u > 0: ECB-time rupiah weaker than JISDOR)
        X = np.c_[x["u"].clip(lower=0), x["u"].clip(upper=0)]
        b, se, r2, n = ols_nw(x["jc1"], X, 1)
        out.append(dict(group=g, test="asym_up_1", b=b[1], se=se[1], r2=r2, n=n))
        out.append(dict(group=g, test="asym_down_1", b=b[2], se=se[2], r2=r2, n=n))
        b, se, r2, n = ols_nw(x["jc5"], X, 5)
        out.append(dict(group=g, test="asym_up_5", b=b[1], se=se[1], r2=r2, n=n))
        out.append(dict(group=g, test="asym_down_5", b=b[2], se=se[2], r2=r2, n=n))
    return pd.DataFrame(out)


def nowcast() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pre-fix nowcast at 08:30 WIB on t+1, for every JISDOR fixing t+1."""
    nc = C.cfg()["clocks"]["nowcast"]
    a = C.cfg()["data"]["availability"]
    j = np.log(C.load_jisdor())
    T = j.index
    times = C.at_local(T, nc["time"], nc["tz"])          # 08:30 WIB on each fixing date
    ecb = C.load_ecb()
    ecb_t = C.at_local(ecb.index, a["ecb_rates"]["time"], a["ecb_rates"]["tz"])
    us = C.load_us()
    us_t = C.at_local(us.index, a["us_close"]["time"], a["us_close"]["tz"])
    X = pd.DataFrame(index=T)
    X["e"] = C.asof(np.log(ecb["IDR"]), ecb_t, times)
    X["asia"] = C.asof(ecb["asia_index"], ecb_t, times)
    X["dxy"] = C.asof(ecb["log_dxy"], ecb_t, times)
    X["vix"] = C.asof(us["vix"], us_t, times)
    X["ust10"] = C.asof(us["ust10"], us_t, times)
    X["j_prev"] = j.shift(1)                             # JISDOR(t), known at 08:30 WIB t+1
    F = pd.DataFrame(index=T)
    F["y"] = j - X["j_prev"]
    F["gap"] = X["e"] - X["j_prev"]
    # changes since the previous nowcast time (information that arrived overnight)
    F["d_asia"] = X["asia"].diff()
    F["d_dxy"] = X["dxy"].diff()
    F["d_vix"] = X["vix"].diff() / 100
    F["d_ust"] = X["ust10"].diff() / 100
    F["lag"] = F["y"].shift(1)
    cols = ["gap", "d_asia", "d_dxy", "d_vix", "d_ust", "lag"]
    first = pd.Timestamp(C.cfg()["evaluation"]["first_origin"]["jisdor"])
    rows = []
    yv, Xv = F["y"].to_numpy(), F[cols].to_numpy()
    ok = np.isfinite(yv) & np.all(np.isfinite(Xv), axis=1)
    for k in range(len(T)):
        if T[k] < first or not ok[k]:
            continue
        js = np.arange(max(0, k - nc["window"]), k)
        js = js[ok[js]]
        if len(js) < nc["min_train"]:
            continue
        X1 = np.c_[np.ones(len(js)), Xv[js]]
        bf = np.linalg.lstsq(X1, yv[js], rcond=None)[0]
        bg = np.linalg.lstsq(X1[:, :2], yv[js], rcond=None)[0]
        rows.append(dict(date=T[k], y=yv[k], rw=0.0, raw_gap=Xv[k, 0],
                         gap_ols=bg[0] + bg[1] * Xv[k, 0], full=bf[0] + Xv[k] @ bf[1:],
                         gap_coef=bg[1], level_prev=float(np.exp(X["j_prev"].iat[k]))))
    R = pd.DataFrame(rows).set_index("date")
    ev = []
    groups = {"all": slice(None)}
    groups.update({k: slice(*v) for k, v in subperiods().items()})
    groups.update({str(y): slice(f"{y}-01-01", f"{y}-12-31") for y in range(2015, 2027)})
    for g, sl in groups.items():
        x = R.loc[sl]
        if len(x) < 30:
            continue
        lr = np.abs(x["y"] - x["rw"])
        for m in ("rw", "raw_gap", "gap_ols", "full"):
            lm = np.abs(x["y"] - x[m])
            dm = C.dm_test(lm, lr, 1) if m != "rw" else dict(p=np.nan, p_one=np.nan)
            mae_idr = np.mean(np.abs(np.exp(x["y"]) - np.exp(x[m])) * x["level_prev"])
            hit = np.mean(np.sign(x[m]) == np.sign(x["y"])) if m != "rw" else np.nan
            ev.append(dict(group=g, model=m, n=len(x), mae_pct=100 * lm.mean(), mae_idr=mae_idr,
                           rel_mae=lm.mean() / lr.mean(), dm_p=dm["p"], dm_p_one=dm["p_one"], direction_hit=hit))
    return R, pd.DataFrame(ev)


def fomc() -> tuple[pd.DataFrame, pd.DataFrame]:
    fc = C.cfg()["clocks"]["fomc"]
    j = np.log(C.load_jisdor())
    e = np.log(C.load_ecb()["IDR"])
    jt = C.jisdor_fixings(j.index)
    et = C.at_local(e.index, fc["ecb_fixing_time"], "Europe/Berlin")
    ev = C.load_fomc()
    ev = ev[(ev["utc"] > jt[0]) & (ev["utc"] < jt[-1])]
    rows = []
    for _, r in ev.iterrows():
        kj = int(np.searchsorted(jt, r["utc"], side="right") - 1)
        ke = int(np.searchsorted(et, r["utc"], side="right") - 1)
        if kj < 0 or ke < 0 or kj + 4 >= len(j) or ke + 4 >= len(e):
            continue
        row = dict(datetime_et=r["datetime_et"], mp=100 * r["jk_mp_median"], cbi=100 * r["jk_cbi_median"],
                   gap_j=(j.index[kj + 1] - j.index[kj]).days, gap_e=(e.index[ke + 1] - e.index[ke]).days)
        # Require the same baseline trading date. At each horizon require
        # every intervening pair to be same-date, in Jakarta-first order.
        matched = j.index[kj] == e.index[ke]
        row.update(prev_j=jt[kj], prev_e=et[ke])
        for k in [0] + fc["catch_up_fixings"]:
            ij, ie = kj + 1 + k, ke + 1 + k
            matched = matched and j.index[ij] == e.index[ie] and jt[ij] < et[ie]
            row[f"matched{k}"] = bool(matched)
            row[f"jt{k}"], row[f"et{k}"] = jt[ij], et[ie]
            row[f"dj{k}"] = j.iat[kj + 1 + k] - j.iat[kj]
            row[f"de{k}"] = e.iat[ke + 1 + k] - e.iat[ke]
        rows.append(row)
    E = pd.DataFrame(rows)
    E = E[(E["gap_j"] <= 5) & (E["gap_e"] <= 5)].reset_index(drop=True)
    sd = E[["mp", "cbi"]].std()
    E["mp_s"], E["cbi_s"] = E["mp"] / sd["mp"], E["cbi"] / sd["cbi"]
    out = []
    for k in [0] + fc["catch_up_fixings"]:
        for sample, g in (("all", E), ("matched", E[E[f"matched{k}"]])):
            # Same full-event shock units for both samples, including paired contrast.
            if len(g) <= 3 or np.linalg.matrix_rank(np.c_[np.ones(len(g)), g[["mp_s", "cbi_s"]]]) < 3:
                raise ValueError(f"insufficient {sample} FOMC sample at k={k}")
            for name, y in (("jisdor", 100 * g[f"dj{k}"]), ("ecb", 100 * g[f"de{k}"]),
                            ("jisdor_minus_ecb", 100 * (g[f"dj{k}"] - g[f"de{k}"]))):
                b, se, r2, n = ols_nw(y, g[["mp_s", "cbi_s"]], 0)
                out.append(dict(sample=sample, series=name, fixings_after=k, b_mp=b[1], se_mp=se[1],
                                b_cbi=b[2], se_cbi=se[2], r2=r2, n=n))
    res = pd.DataFrame(out)
    res.attrs["sd_bp"] = sd.to_dict()
    return E, res


def run() -> dict:
    D = pairs()
    sp = split_table(D)
    pt = passthrough(D)
    R, nev = nowcast()
    E, fres = fomc()
    sp.to_csv(C.OUT / "c_split.csv", index=False)
    pt.to_csv(C.OUT / "c_passthrough.csv", index=False)
    R.to_csv(C.OUT / "c_nowcast_rows.csv")
    nev.to_csv(C.OUT / "c_nowcast_eval.csv", index=False)
    E.to_csv(C.OUT / "c_fomc_events.csv", index=False)
    fres[fres["sample"] == "all"].to_csv(C.OUT / "c_fomc.csv", index=False)
    fres[fres["sample"] == "matched"].to_csv(C.OUT / "c_fomc_matched.csv", index=False)
    diag = {"n_pairs": int(len(D)), "pairs_first": str(D.index.min().date()), "pairs_last": str(D.index.max().date()),
            "n_nowcast": int(len(R)), "n_fomc": int(len(E)), "fomc_sd_bp": {k: round(v, 3) for k, v in fres.attrs["sd_bp"].items()},
            "fomc_first": str(E["datetime_et"].min()), "fomc_last": str(E["datetime_et"].max()),
            "nowcast_gap_coef_last": round(float(R["gap_coef"].iloc[-1]), 3)}
    (C.OUT / "c_diag.json").write_text(json.dumps(diag, indent=1))
    return diag


if __name__ == "__main__":
    print(json.dumps(run(), indent=1))
