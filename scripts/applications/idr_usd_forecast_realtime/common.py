"""Shared code for the real-time USD/IDR forecasting study.

Conventions
-----------
* s_t is the log USD/IDR rate on a clock ("ecb" or "jisdor"); a positive change
  is a rupiah depreciation. Forecasts are of s_{t+h} - s_t, h in business days
  of the clock's own calendar.
* An origin is the moment just after the clock's fixing is published. Every
  input enters the information set at an origin only if it was observable by
  then (``availability`` in config.yaml). ``build_panel`` aligns every input on
  UTC timestamps with an as-of merge, so no model can see a later value.
* Estimated models use only pairs (j, j+h) with j+h <= t, i.e. targets already
  realised at the origin.
"""
from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

import fed_shocks

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent.parent.parent
OUT = HERE / "outputs" / "recursive"


@lru_cache(maxsize=1)
def cfg() -> dict:
    return yaml.safe_load((HERE / "config.yaml").read_text())


def staging() -> Path:
    return PROJECT_ROOT / cfg()["data"]["staging"]


# ------------------------------------------------------------------ loaders
def load_ecb() -> pd.DataFrame:
    return pd.read_csv(staging() / "ecb_daily.csv", index_col=0, parse_dates=True)


def load_jisdor() -> pd.Series:
    return pd.read_csv(staging() / "jisdor_daily.csv", index_col=0, parse_dates=True)["jisdor"]


def load_us() -> pd.DataFrame:
    return pd.read_csv(staging() / "us_daily.csv", index_col=0, parse_dates=True)


def load_bi() -> pd.Series:
    return pd.read_csv(staging() / "bi_rate_daily.csv", index_col=0, parse_dates=True)["bi_rate_spliced"]


def load_monthly() -> pd.DataFrame:
    return pd.read_csv(staging() / "monthly.csv", index_col=0, parse_dates=True)


def load_fomc() -> pd.DataFrame:
    ev = pd.read_csv(staging() / "fomc_events.csv", parse_dates=["datetime_et"])
    ev["utc"] = ev["datetime_et"].dt.tz_localize("America/New_York").dt.tz_convert("UTC")
    return ev


# ------------------------------------------------------------- timestamps
def at_local(dates, hhmm: str, tz: str) -> pd.DatetimeIndex:
    """UTC timestamps of local time hhmm on each date."""
    d = pd.DatetimeIndex(dates).normalize() + pd.Timedelta(hours=int(hhmm[:2]), minutes=int(hhmm[3:]))
    return d.tz_localize(tz).tz_convert("UTC")


def jisdor_times(dates, before: str, after: str, switch="2026-04-01") -> pd.DatetimeIndex:
    dates = pd.DatetimeIndex(dates)
    a, b = at_local(dates, before, "Asia/Jakarta"), at_local(dates, after, "Asia/Jakarta")
    return a.where(dates < pd.Timestamp(switch), b)


def jisdor_fixings(dates):
    """Window ends, using the later bound during temporary shortened hours."""
    fc = cfg()["clocks"]["fomc"]
    normal = jisdor_times(dates, fc["jisdor_fixing_time"], fc["jisdor_fixing_time_from_2026_04_01"])
    return normal.where(pd.DatetimeIndex(dates) >= pd.Timestamp("2021-04-05"),
                        at_local(dates, "09:45", "Asia/Jakarta"))


def origin_times(clock: str, dates) -> pd.DatetimeIndex:
    c = cfg()["data"]["clocks"][clock]
    if clock == "ecb":
        return at_local(dates, c["origin_time"], c["tz"])
    afternoon = jisdor_times(dates, c["origin_time"], c["origin_time_from_2026_04_01"])
    # Keep the registered 15-minute buffer after scheduled publication.
    return afternoon.where(pd.DatetimeIndex(dates) >= pd.Timestamp("2021-04-05"),
                           at_local(dates, "10:15", "Asia/Jakarta"))


def asof(values: pd.Series, avail_utc: pd.DatetimeIndex, origins_utc: pd.DatetimeIndex) -> np.ndarray:
    """Last value whose availability time is <= each origin time."""
    left = pd.DataFrame({"t": origins_utc}).reset_index()
    right = pd.DataFrame({"t": avail_utc, "v": np.asarray(values, float)}).dropna().sort_values("t")
    m = pd.merge_asof(left.sort_values("t"), right, on="t", direction="backward")
    return m.sort_values("index")["v"].to_numpy()


# ------------------------------------------------------------ the panel
def target_series(clock: str) -> pd.Series:
    if clock == "ecb":
        e = load_ecb()
        return np.log(e["IDR"]).rename("s")
    return np.log(load_jisdor()).rename("s")


def build_panel(clock: str, through=None) -> pd.DataFrame:
    """One row per fixing on the clock; every column is known at that origin."""
    a = cfg()["data"]["availability"]
    s = target_series(clock)
    if through is not None:
        s = s.loc[:through]
    dates = s.index
    o = origin_times(clock, dates)
    P = pd.DataFrame(index=dates)
    P["s"] = s.values
    P["origin_utc"] = o
    ecb = load_ecb()
    ecb_t = at_local(ecb.index, a["ecb_rates"]["time"], a["ecb_rates"]["tz"])
    for col, src in (("dxy", "log_dxy"), ("asia", "asia_index"), ("ecb_s", "IDR")):
        v = np.log(ecb[src]) if src == "IDR" else ecb[src]
        P[col] = asof(v, ecb_t, o)
    us = load_us()
    us_t = at_local(us.index, a["us_close"]["time"], a["us_close"]["tz"])
    for col in ("vix", "ust2", "ust10"):
        P[col] = asof(us[col], us_t, o)
    eff = us["effr"].dropna()
    eff_t = at_local(eff.index + pd.offsets.BDay(1), a["effr"]["time"], a["effr"]["tz"])
    P["effr"] = asof(eff, eff_t, o)
    br = us["brent"].dropna()
    P["brent"] = asof(np.log(br), at_local(br.index, a["brent"]["time"], a["brent"]["tz"]), o)
    bi = load_bi().dropna()
    P["bi"] = asof(bi, at_local(bi.index, a["bi_rate"]["time"], a["bi_rate"]["tz"]), o)
    # monthly inputs: month m usable from the first day of m+2
    mon = load_monthly()
    m_av = at_local(mon.index + pd.DateOffset(months=2), "00:00", "UTC")
    logq = np.log(mon["idr_avg"]) - np.log(mon["cpi_id"]) + np.log(mon["us_cpi"])
    yrs = cfg()["models"]["ppp_pull"]["anchor_years"]
    anchor = logq.rolling(12 * yrs, min_periods=12 * yrs).mean()
    cdiff = np.log(mon["cpi_id"]) - np.log(mon["us_cpi"])
    ok = cdiff.notna()
    P["cdiff"] = asof(cdiff[ok], m_av[ok.values], o)
    P["anchor"] = asof(anchor[ok], m_av[ok.values], o)
    P["ppp_gap"] = P["s"] - P["cdiff"] - P["anchor"]
    res = np.log(mon["reserves"])
    k = cfg()["models"]["policy_reg"]["reserves_change_months"]
    rch = (res - res.shift(k)).dropna()
    P["res_chg"] = asof(rch, at_local(rch.index + pd.DateOffset(months=2), "00:00", "UTC"), o)
    nb = cfg()["models"]["policy_reg"]["bi_change_days"]
    P["bi_chg"] = P["bi"] - P["bi"].shift(nb)
    # Fed shocks announced since the origin w days earlier (bp)
    raw = fed_shocks.read_events(staging() / "raw_fomc_surprises_jk.csv")
    ev = fed_shocks.recursive(raw, o[-1])
    w = cfg()["models"]["fed_reg"]["shock_window_days"]
    cum = {}
    for name, col in (("mp", "jk_mp_median"), ("cbi", "jk_cbi_median")):
        c = ev[col].fillna(0.0).cumsum() * 100.0
        cum[name] = asof(c, pd.DatetimeIndex(ev["utc"]), o)
        cum[name] = np.nan_to_num(cum[name], nan=0.0)
        lagged = np.r_[np.full(w, np.nan), cum[name][:-w]]     # cumulative w origins earlier
        P[f"fed_{name}"] = cum[name] - lagged
    P["fed_last_event"] = asof(pd.Series(np.arange(len(ev)), dtype=float), pd.DatetimeIndex(ev["utc"]), o)
    # regimes (trailing, known at the origin)
    P["stress"] = (P["vix"] > P["vix"].shift(1).rolling(750, min_periods=250).quantile(0.8)).astype(float)
    tr = (P["s"] - P["s"].shift(60)).abs()
    P["trend"] = (tr > tr.shift(1).rolling(750, min_periods=250).quantile(0.8)).astype(float)
    return P


# ------------------------------------------------------------- models
H = tuple(cfg()["evaluation"]["horizons"])


class Data:
    """Arrays of a panel, with the features each estimated model uses."""

    def __init__(self, P: pd.DataFrame):
        self.P = P
        self.dates = P.index
        self.s = P["s"].to_numpy()
        self.n = len(self.s)
        self.r = np.r_[np.nan, np.diff(self.s)]
        m = cfg()["models"]
        d = m["global_ridge"]["change_days"]
        def ch(x):
            x = np.asarray(x, float)
            return np.r_[np.full(d, np.nan), x[d:] - x[:-d]]
        self.X = {
            "carry_reg": np.c_[P["bi"] - P["effr"]],
            "ppp_reg": np.c_[P["ppp_gap"]],
            "global_ridge": np.c_[ch(self.s), ch(P["dxy"]), ch(P["asia"]), ch(P["vix"]) / 100,
                                  ch(P["ust10"]) / 100, ch(P["brent"])],
            "policy_reg": np.c_[P["bi_chg"], P["res_chg"]],
            "fed_reg": np.c_[P["fed_mp"], P["fed_cbi"]],
        }
        self.ok = {k: np.all(np.isfinite(v), axis=1) for k, v in self.X.items()}


def _ols_predict(X, y, x0):
    X1 = np.c_[np.ones(len(y)), X]
    b = np.linalg.lstsq(X1, y, rcond=None)[0]
    return float(b[0] + x0 @ b[1:])


def _ridge_predict(X, y, x0, alpha):
    mu, sd = X.mean(0), X.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    Z = (X - mu) / sd
    b = np.linalg.solve(Z.T @ Z + alpha * np.eye(Z.shape[1]), Z.T @ (y - y.mean()))
    return float(y.mean() + ((x0 - mu) / sd) @ b)


def direct(D: Data, name: str, t: int, h: int, expanding=False):
    """Direct h-step regression; None if it must fall back to the random walk."""
    ev = cfg()["evaluation"]
    if not D.ok[name][t]:
        return None
    hi = t - h                                       # last j with j + h <= t
    lo = 0 if expanding else max(0, hi - ev["roll"] + 1)
    if hi < lo:
        return None
    js = np.arange(lo, hi + 1)
    js = js[D.ok[name][js]]
    if len(js) < ev["min_train"]:
        return None
    X, y = D.X[name][js], D.s[js + h] - D.s[js]
    if name == "global_ridge":
        return _ridge_predict(X, y, D.X[name][t], cfg()["models"]["global_ridge"]["alpha"])
    return _ols_predict(X, y, D.X[name][t])


def f_ar1(D: Data, t: int):
    m = cfg()["models"]["ar1"]
    lo = max(2, t - m["window"] + 1)
    y, x = D.r[lo:t + 1], D.r[lo - 1:t]
    ok = np.isfinite(y) & np.isfinite(x)
    if ok.sum() < 150:
        return {h: 0.0 for h in H}
    X1 = np.c_[np.ones(ok.sum()), x[ok]]
    c, phi = np.linalg.lstsq(X1, y[ok], rcond=None)[0]
    phi = float(np.clip(phi, -m["phi_bound"], m["phi_bound"]))
    out, cum, last = {}, 0.0, D.r[t]
    for j in range(1, max(H) + 1):
        last = c + phi * last
        cum += last
        if j in H:
            out[j] = float(cum)
    return out


class LocalLevel:
    """Random walk plus noise; signal-to-noise ratio by concentrated ML on a
    rolling window, re-estimated every ``reestimate_every`` origins."""

    def __init__(self):
        m = cfg()["models"]["local_level"]
        self.m = m
        self.grid = np.geomspace(m["q_min"], m["q_max"], m["grid"])
        self.q, self.last_est = None, -10 ** 9

    def _filter(self, y, q):
        q = np.atleast_1d(q)
        a, p = np.full(q.shape, y[0]), np.full(q.shape, 1e6)
        ll, sse = np.zeros(q.shape), np.zeros(q.shape)
        for yy in y[1:]:
            p = p + q
            f = p + 1.0
            v = yy - a
            k = p / f
            a, p = a + k * v, p * (1 - k)
            ll += np.log(f)
            sse += v * v / f
        return a, ll, sse

    def __call__(self, D: Data, t: int):
        lo = max(0, t - self.m["window"] + 1)
        y = D.s[lo:t + 1]
        if len(y) < 150:
            return {h: 0.0 for h in H}
        if t - self.last_est >= self.m["reestimate_every"] or self.q is None:
            _, ll, sse = self._filter(y, self.grid)
            n = len(y) - 1
            self.q = self.grid[np.argmin(ll + n * np.log(sse / n))]
            self.last_est = t
        a, _, _ = self._filter(y, self.q)
        return {h: float(a[0] - D.s[t]) for h in H}


def point_forecasts(D: Data, t: int, ll: LocalLevel) -> dict:
    """All point forecasts at origin t: {model: {h: forecast}} and fallbacks."""
    m = cfg()["models"]
    r = D.r
    out, fb = {}, {}
    out["rw"] = {h: 0.0 for h in H}
    mu = float(np.nanmean(r[max(1, t - m["drift"]["window"] + 1):t + 1]))
    out["drift"] = {h: h * mu for h in H}
    out["ar1"] = f_ar1(D, t)
    out["local_level"] = ll(D, t)
    diff = (D.P["bi"].iat[t] - D.P["effr"].iat[t]) / 100.0
    out["uip"] = {h: (h / 252.0) * diff if np.isfinite(diff) else 0.0 for h in H}
    fb["uip"] = not np.isfinite(diff)
    g = D.P["ppp_gap"].iat[t]
    hl = m["ppp_pull"]["half_life_years"] * 252.0
    out["ppp_pull"] = {h: -(1 - 0.5 ** (h / hl)) * g if np.isfinite(g) else 0.0 for h in H}
    fb["ppp_pull"] = not np.isfinite(g)
    mm = m["momentum"]
    mom = float(np.nanmean(r[max(1, t - mm["lookback"] + 1):t + 1]))
    rho = 0.5 ** (1.0 / mm["decay_half_life"])
    out["momentum"] = {h: mom * rho * (1 - rho ** h) / (1 - rho) for h in H}
    for name in ("carry_reg", "ppp_reg", "global_ridge", "policy_reg", "fed_reg"):
        exp = name == "fed_reg"
        res = {h: direct(D, name, t, h, expanding=exp) for h in H}
        fb[name] = {h: v is None for h, v in res.items()}
        out[name] = {h: (0.0 if v is None else v) for h, v in res.items()}
    mem = m["combination"]["members"]
    out["combination"] = {h: float(np.mean([out[k][h] for k in mem])) for h in H}
    return out, fb


# ------------------------------------------------------------ statistics
def nw_lag(h: int, n: int) -> int:
    return max(1, min(math.ceil(1.5 * h), n // 3))


def lrv(d: np.ndarray, L: int) -> float:
    d = d - d.mean()
    n = len(d)
    g = [np.dot(d[k:], d[:n - k]) / n for k in range(L + 1)]
    return g[0] + 2 * sum((1 - k / (L + 1)) * g[k] for k in range(1, L + 1))


def dm_test(loss_m, loss_b, h):
    """Diebold-Mariano with Newey-West (lag max(1, ceil(1.5h))) and HLN; t(n-1).
    Negative statistic = model better. Returns two-sided and one-sided p."""
    from scipy import stats
    d = np.asarray(loss_m, float) - np.asarray(loss_b, float)
    n = len(d)
    if n < 20:
        return dict(stat=np.nan, p=np.nan, p_one=np.nan)
    v = lrv(d, nw_lag(h, n))
    if v <= 0:
        return dict(stat=np.nan, p=np.nan, p_one=np.nan)
    stat = d.mean() / math.sqrt(v / n)
    if n > 2 * h:
        stat *= math.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return dict(stat=float(stat), p=float(2 * stats.t.sf(abs(stat), n - 1)),
                p_one=float(stats.t.cdf(stat, n - 1)))


def clark_west(e_b, e_m, f_m, h):
    """Clark-West (2007) MSPE-adjusted test of a model nesting the random walk
    (benchmark forecast 0). One-sided p (model better)."""
    from scipy import stats
    e_b, e_m, f_m = (np.asarray(x, float) for x in (e_b, e_m, f_m))
    adj = e_b ** 2 - (e_m ** 2 - f_m ** 2)
    n = len(adj)
    if n < 20 or np.allclose(adj, adj[0]):
        return dict(stat=np.nan, p_one=np.nan)
    v = lrv(adj, nw_lag(h, n))
    stat = adj.mean() / math.sqrt(v / n) if v > 0 else np.nan
    return dict(stat=float(stat), p_one=float(stats.norm.sf(stat)) if np.isfinite(stat) else np.nan)


def holm(p: dict) -> dict:
    items = sorted((v, k) for k, v in p.items() if np.isfinite(v))
    m, out, run = len(items), {}, 0.0
    for i, (v, k) in enumerate(items):
        run = max(run, min(1.0, (m - i) * v))
        out[k] = run
    return {k: out.get(k, np.nan) for k in p}


def giacomini_white(loss_m, loss_b, z, h):
    """Conditional predictive ability test (Giacomini-White 2006) with
    instruments z (n x q, including a constant); Wald with HAC; chi2(q)."""
    from scipy import stats
    d = np.asarray(loss_m, float) - np.asarray(loss_b, float)
    Z = np.asarray(z, float)
    W = Z * d[:, None]
    n, q = W.shape
    mu = W.mean(0)
    Wc = W - mu
    L = nw_lag(h, n)
    S = Wc.T @ Wc / n
    for k in range(1, L + 1):
        G = Wc[k:].T @ Wc[:-k] / n
        S += (1 - k / (L + 1)) * (G + G.T)
    try:
        stat = float(n * mu @ np.linalg.solve(S, mu))
    except np.linalg.LinAlgError:
        return dict(stat=np.nan, p=np.nan)
    return dict(stat=stat, p=float(stats.chi2.sf(stat, q)))


def mcs(losses: dict, h: int, alpha: float, B: int, seed: int):
    """Hansen-Lunde-Nason model confidence set, Tmax statistic, moving-block
    bootstrap with block max(5, h). Returns {model: MCS p-value}."""
    names = list(losses)
    Lm = np.column_stack([losses[k] for k in names])
    n = Lm.shape[0]
    blk = max(5, h)
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / blk))
    idx = []
    for _ in range(B):
        st = rng.integers(0, n - blk + 1, nb)
        idx.append(np.concatenate([np.arange(a, a + blk) for a in st])[:n])
    idx = np.array(idx)
    alive = list(range(len(names)))
    pvals = {}
    p_run = 0.0
    while len(alive) > 1:
        L = Lm[:, alive]
        dbar_i = L.mean(1, keepdims=True)
        d = L - dbar_i                                  # d_i. = L_i - mean_j L_j
        dbar = d.mean(0)
        boot = np.stack([d[ix].mean(0) for ix in idx])  # B x m
        var = ((boot - dbar) ** 2).mean(0)
        var = np.where(var > 0, var, np.nan)
        t = dbar / np.sqrt(var)
        Tmax = np.nanmax(t)
        tb = (boot - dbar) / np.sqrt(var)
        p = float(np.mean(np.nanmax(tb, axis=1) >= Tmax))
        p_run = max(p_run, p)
        worst = alive[int(np.nanargmax(t))]
        pvals[names[worst]] = p_run
        alive.remove(worst)
    pvals[names[alive[0]]] = 1.0
    return pvals


def crps_gauss(mu, sig, y):
    from scipy import stats
    z = (y - mu) / sig
    return sig * (z * (2 * stats.norm.cdf(z) - 1) + 2 * stats.norm.pdf(z) - 1 / math.sqrt(math.pi))


def crps_sample(samples, y):
    s = np.sort(np.asarray(samples, float))
    n = len(s)
    t1 = np.mean(np.abs(s - y))
    t2 = 2.0 * np.sum((2 * np.arange(1, n + 1) - n - 1) * s) / (n * n)
    return t1 - 0.5 * t2


def ewma_sigma_path(r: np.ndarray, lam: float, burn: int = 60) -> np.ndarray:
    """EWMA daily volatility known at each origin (uses r up to and including t)."""
    out = np.full(len(r), np.nan)
    v = None
    seen = []
    for t in range(1, len(r)):
        x = r[t]
        if not np.isfinite(x):
            out[t] = out[t - 1]
            continue
        if v is None:
            seen.append(x)
            if len(seen) >= 5:
                v = float(np.mean(np.square(seen[:burn])))
            continue
        v = lam * v + (1 - lam) * x * x
        out[t] = math.sqrt(v)
    return out
