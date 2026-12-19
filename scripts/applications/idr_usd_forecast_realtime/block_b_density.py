"""Block B: predictive bands for the random walk and the combination forecast.

Five pre-registered band methods (config.yaml, density.methods), each centred on
the model's point forecast:

  gauss_ewma  normal, variance h * sigma_t^2 (EWMA, lambda 0.94)
  emp_ewma    sigma_t sqrt(h) times the last 250 realised standardised h-step errors
  emp_long    the same with every realised standardised error (expanding)
  garch_t     GARCH(1,1) with Student-t innovations, re-estimated every 20 origins
              on 1,000 days; t quantiles at h = 1, normal for h > 1
  drift_unc   normal, variance h sigma_t^2 + h^2 tau_t^2, tau_t^2 the variance of
              the 250-day mean daily change over the previous 1,250 days

Every method is represented by 199 quantiles (tau = 0.005, ..., 0.995): coverage
uses the 10/90 and 2.5/97.5 quantiles, CRPS is twice the mean pinball loss over
the grid, PIT is the interpolated grid CDF. PIT uniformity is tested on
non-overlapping origins (every h-th).

Outputs: b_density_rows_<clock>.csv.gz, b_density_eval.csv, b_density_split.csv,
b_diag.json.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, signal, stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

TAU = np.round(np.arange(1, 200) / 200.0, 3)          # 0.005 ... 0.995
ZN = stats.norm.ppf(TAU)
METHODS = ["gauss_ewma", "emp_ewma", "emp_long", "garch_t", "drift_unc"]


def garch_fit(x: np.ndarray):
    """GARCH(1,1)-t MLE on percent returns x (demeaned). Returns (w, a, b, nu)."""
    x = x - x.mean()
    v0 = x.var()

    def nll(p):
        w, a, b, nu = p
        if w <= 0 or a < 0 or b < 0 or a + b >= 0.999 or nu <= 2.05:
            return 1e10
        s2 = np.empty(len(x))
        s2[0] = v0
        s2[1:] = signal.lfilter([1.0], [1.0, -b], w + a * x[:-1] ** 2, zi=[b * v0])[0]
        z2 = x ** 2 / s2
        c = math.lgamma((nu + 1) / 2) - math.lgamma(nu / 2) - 0.5 * math.log(math.pi * (nu - 2))
        return -np.sum(c - 0.5 * np.log(s2) - (nu + 1) / 2 * np.log1p(z2 / (nu - 2)))

    best = None
    for start in ([0.05 * v0, 0.08, 0.90, 6.0], [0.10 * v0, 0.15, 0.80, 4.0]):
        r = optimize.minimize(nll, start, method="Nelder-Mead",
                              options={"maxiter": 2000, "xatol": 1e-6, "fatol": 1e-6})
        if best is None or r.fun < best.fun:
            best = r
    return best.x


class Garch:
    def __init__(self):
        g = C.cfg()["density"]["methods"]["garch_t"]
        self.win, self.every = g["window"], g["reestimate_every"]
        self.p, self.last = None, -10 ** 9
        self.s2 = None

    def update(self, r100: np.ndarray, t: int):
        """Fit if due; return (sigma2_{t+1}, params) in percent^2."""
        if self.p is None or t - self.last >= self.every:
            x = r100[max(1, t - self.win + 1):t + 1]
            x = x[np.isfinite(x)]
            self.p = garch_fit(x)
            self.last = t
            w, a, b, _ = self.p
            xm = x - x.mean()
            s2 = xm.var()
            for v in xm:
                s2 = w + a * v ** 2 + b * s2
            self.s2 = float(s2)
            self.mean = x.mean()
        else:
            w, a, b, _ = self.p
            v = r100[t] - self.mean
            self.s2 = w + a * v ** 2 + b * self.s2
        return self.s2, self.p

    @staticmethod
    def h_var(s2next, p, h):
        w, a, b, _ = p
        per = a + b
        vbar = w / (1 - per)
        k = np.arange(h)
        return float(np.sum(vbar + per ** k * (s2next - vbar)))


def quantile_rows(clock: str, F: pd.DataFrame, keep=(), *, register_only=False) -> pd.DataFrame:
    """Score every (model, h, origin, method); quantile vectors of origins in
    `keep` are returned in out.attrs['kept'] (used by block E)."""
    dcfg = C.cfg()["density"]
    P = C.build_panel(clock)
    s = P["s"].to_numpy()
    r = np.r_[np.nan, np.diff(s)]
    lam = dcfg["methods"]["gauss_ewma"]["lambda"]
    sig = C.ewma_sigma_path(r, lam)
    du = dcfg["methods"]["drift_unc"]
    drift = pd.Series(r).rolling(du["drift_window"], min_periods=du["drift_window"]).mean()
    tau2 = drift.rolling(du["drift_history"], min_periods=250).var().to_numpy()
    g = Garch()
    garch_s2 = np.full(len(s), np.nan)
    garch_p = [None] * len(s)
    t0 = int(F["t"].min())
    for t in range(t0, len(s)):
        garch_s2[t], garch_p[t] = g.update(100 * r, t)
    rows, kept = [], {}
    # For registration use each challenger's own past residuals under
    # the winning RW method. Only the final quantiles need to be constructed.
    models = F["model"].unique() if register_only else dcfg["models"]
    for model in models:
        Fm = F[F["model"] == model]
        for h in C.H:
            Fh = Fm[Fm["h"] == h].sort_values("t")
            ts, f, act = Fh["t"].to_numpy(), Fh["f"].to_numpy(), Fh["actual"].to_numpy()
            scale = sig[ts] * math.sqrt(h)
            z_real = (act - f) / scale                      # realised standardised errors
            realised_at = ts + h                            # origin index when known
            for i, t in enumerate(ts):
                if (register_only and t not in keep) or not np.isfinite(scale[i]):
                    continue
                known = np.flatnonzero(realised_at[:i] <= t)   # errors realised by origin t
                zk = z_real[known]
                zk = zk[np.isfinite(zk)]
                q = {}
                q["gauss_ewma"] = f[i] + scale[i] * ZN
                me = dcfg["methods"]["emp_ewma"]
                ze = zk[-me["errors"]:]
                q["emp_ewma"] = (f[i] + scale[i] * np.quantile(ze, TAU)) if len(ze) >= me["min_errors"] else q["gauss_ewma"]
                q["emp_long"] = (f[i] + scale[i] * np.quantile(zk, TAU)) if len(zk) >= dcfg["methods"]["emp_long"]["min_errors"] else q["gauss_ewma"]
                s2n, p = garch_s2[t], garch_p[t]
                sd_g = math.sqrt(Garch.h_var(s2n, p, h)) / 100.0
                if h == 1:
                    nu = p[3]
                    q["garch_t"] = f[i] + sd_g * stats.t.ppf(TAU, nu) * math.sqrt((nu - 2) / nu)
                else:
                    q["garch_t"] = f[i] + sd_g * ZN
                tv = tau2[t] if np.isfinite(tau2[t]) else 0.0
                q["drift_unc"] = f[i] + math.sqrt(scale[i] ** 2 + h * h * tv) * ZN
                if t in keep:
                    kept.update({(model, h, int(t), mth): q[mth] for mth in METHODS})
                for mth in METHODS:
                    rows.append((clock, model, h, int(t), mth, act[i], *score_q(q[mth], act[i])))
    out = pd.DataFrame(rows, columns=["clock", "model", "h", "t", "method", "actual",
                                      "in80", "in95", "width95", "crps", "pit"])
    out["date"] = P.index[out["t"].to_numpy()]
    out["stress"] = P["stress"].to_numpy()[out["t"]]
    out["trend"] = P["trend"].to_numpy()[out["t"]]
    out.attrs["kept"] = kept
    return out


I10, I90 = int(np.searchsorted(TAU, 0.10)), int(np.searchsorted(TAU, 0.90))
I025, I975 = int(np.searchsorted(TAU, 0.025)), int(np.searchsorted(TAU, 0.975))


def score_q(qs: np.ndarray, y: float):
    """Coverage, 95% width, CRPS (twice the mean pinball loss) and PIT of a
    199-quantile forecast; NaN scores when the target is not yet realised."""
    w95 = 100 * (qs[I975] - qs[I025])
    if not np.isfinite(y):
        return (np.nan, np.nan, w95, np.nan, np.nan)
    pin = np.where(y >= qs, TAU * (y - qs), (1 - TAU) * (qs - y))
    below = int((qs <= y).sum())
    return (float(qs[I10] <= y <= qs[I90]), float(qs[I025] <= y <= qs[I975]), w95,
            100 * 2 * float(pin.mean()), min(max((below + 0.5) / (len(TAU) + 1), 0.0025), 0.9975))


def evaluate(S: pd.DataFrame, clock: str):
    ev = C.cfg()["evaluation"]
    first = pd.Timestamp(ev["first_origin"][clock])
    S = S[(S["date"] >= first) & S["actual"].notna()]
    res, split = [], []
    for (model, h), G in S.groupby(["model", "h"]):
        base = G[G["method"] == "gauss_ewma"].set_index("t")["crps"]
        for mth in METHODS:
            g = G[G["method"] == mth].set_index("t")
            dm = C.dm_test(g["crps"].loc[base.index], base, h) if mth != "gauss_ewma" else dict(p=np.nan, stat=np.nan)
            pit = g["pit"].iloc[::h].to_numpy()                       # non-overlapping
            ks = stats.kstest(pit, "uniform")
            zz = stats.norm.ppf(pit)
            # Berkowitz (2001) LR test of N(0,1) iid against AR(1) normal
            x, xl = zz[1:], zz[:-1]
            X1 = np.c_[np.ones(len(xl)), xl]
            b = np.linalg.lstsq(X1, x, rcond=None)[0]
            u = x - X1 @ b
            s2 = u.var()
            # A clipped PIT can be constant. In this case the unrestricted
            # Gaussian likelihood has no finite maximum.
            lr = np.nan
            if s2 > 0 and np.ptp(xl) > 0 and len(x) > 2:
                ll1 = -0.5 * len(x) * (math.log(2 * math.pi * s2) + 1)
                ll0 = -0.5 * np.sum(math.log(2 * math.pi) + x ** 2)
                lr = 2 * (ll1 - ll0)
            res.append(dict(clock=clock, model=model, h=h, method=mth, n=len(g),
                            cov80=g["in80"].mean(), cov95=g["in95"].mean(), width95=g["width95"].mean(),
                            crps=g["crps"].mean(), rel_crps=g["crps"].mean() / base.mean(),
                            dm_stat=dm["stat"], dm_p=dm["p"], n_pit=len(pit), ks_p=ks.pvalue,
                            berkowitz_p=float(stats.chi2.sf(lr, 3))))
            dates = g["date"]
            groups = {f"period:{k}": (dates >= v[0]) & (dates <= v[1]) for k, v in ev["periods"].items()}
            groups.update({"regime:stress": g["stress"] == 1, "regime:calm": g["stress"] == 0,
                           "regime:trend": g["trend"] == 1, "regime:no_trend": g["trend"] == 0})
            for k, msk in groups.items():
                if msk.sum() < 30:
                    continue
                gg = g[msk.to_numpy()]
                split.append(dict(clock=clock, model=model, h=h, method=mth, group=k, n=len(gg),
                                  cov80=gg["in80"].mean(), cov95=gg["in95"].mean(), crps=gg["crps"].mean()))
    return pd.DataFrame(res), pd.DataFrame(split)


def run(clocks=("ecb", "jisdor")) -> dict:
    diag, R, SP = {}, [], []
    for clock in clocks:
        t0 = time.time()
        F = pd.read_csv(C.OUT / f"a_forecasts_{clock}.csv.gz", parse_dates=["date"])
        F = F[F["model"].isin(C.cfg()["density"]["models"])]
        S = quantile_rows(clock, F)
        S.to_csv(C.OUT / f"b_density_rows_{clock}.csv.gz", index=False)
        r, sp = evaluate(S, clock)
        R.append(r); SP.append(sp)
        diag[clock] = {"rows": int(len(S)), "seconds": round(time.time() - t0, 1)}
        print(f"  {clock}: {len(S):,d} band rows in {diag[clock]['seconds']} s")
    pd.concat(R).to_csv(C.OUT / "b_density_eval.csv", index=False)
    pd.concat(SP).to_csv(C.OUT / "b_density_split.csv", index=False)
    (C.OUT / "b_diag.json").write_text(json.dumps(diag, indent=1))
    return diag


if __name__ == "__main__":
    print(json.dumps(run(), indent=1))
