"""Block C: panel model of the equilibrium real effective exchange rate."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

import common as C

K = C.CFG["block_c"]
XS = list(K["regressors"])


def load(start=None) -> pd.DataFrame:
    d = pd.read_csv(C.ST / "annual.csv").sort_values(["iso", "year"])
    g = d.groupby("iso")
    for v in ("nfa", "debt", "open"):
        d[f"{v}_l1"] = g[v].shift(1)
    return d[d.year.between(start or K["sample"][0], K["sample"][1])].dropna(subset=["reer", *XS])[["iso", "year", "reer", *XS]].reset_index(drop=True)


def twoway(d: pd.DataFrame, cols, unit="iso") -> np.ndarray:
    """Residuals from country and year dummies (exact for unbalanced panels)."""
    D = np.c_[pd.get_dummies(d[unit]).to_numpy(float), pd.get_dummies(d.year).to_numpy(float)[:, 1:]]
    V = d[cols].to_numpy(float)
    return V - D @ np.linalg.lstsq(D, V, rcond=None)[0]


def dols(d: pd.DataFrame, unit="iso", y="reer", first=None):
    """Within (country, year) OLS with one lead and lag of each difference."""
    d = d.copy()
    extra = []
    g = d.groupby(unit)
    for v in XS:
        dv = g[v].diff()
        for k in (-1, 0, 1):
            d[f"d{k}_{v}"] = dv.groupby(d[unit]).shift(k)
            extra.append(f"d{k}_{v}")
    e = d.dropna(subset=extra)
    if first is not None:      # earlier years used only to form differences
        e = e[e.year >= first]
    W = twoway(e, [y, *XS, *extra], unit)
    X, yy = W[:, 1:], W[:, 0]
    b = np.linalg.lstsq(X, yy, rcond=None)[0]
    u = yy - X @ b
    XX = np.linalg.pinv(X.T @ X)
    S = sum(np.outer(s, s) for s in (X[i].T @ u[i] for i in e.groupby(unit).indices.values()))
    G = e[unit].nunique()
    se = np.sqrt(np.diag(XX @ S @ XX) * G / (G - 1))
    return b[: len(XS)], se[: len(XS)], len(e), 1 - u @ u / (yy @ yy)


def gaps(d: pd.DataFrame, b: np.ndarray, y="reer") -> np.ndarray:
    """Misalignment: actual minus fitted long-run value, net of country and year means."""
    t = d.assign(r=d[y] - d[XS].to_numpy() @ b)
    return twoway(t, ["r"])[:, 0]


def tbar(d: pd.DataFrame, r: np.ndarray) -> float:
    out = []
    for i in d.groupby("iso").indices.values():
        if len(i) < K["min_years_country_dynamics"]:
            continue
        x = r[i]
        dx = np.diff(x)
        Z = np.c_[x[1:-1], dx[:-1], np.ones(len(dx) - 1)]
        b, _, _, _ = np.linalg.lstsq(Z, dx[1:], rcond=None)
        e = dx[1:] - Z @ b
        out.append(b[0] / np.sqrt(e @ e / (len(e) - 3) * np.linalg.inv(Z.T @ Z)[0, 0]))
    return float(np.mean(out))


def pmg(d: pd.DataFrame, th0: np.ndarray):
    """Pooled mean group ARDL(1,1) on year-demeaned data (Pesaran, Shin and Smith 1999)."""
    q = d.copy()
    q[["reer", *XS]] -= q.groupby("year")[["reer", *XS]].transform("mean")
    P = []
    for _, g in q.groupby("iso"):
        if len(g) < K["min_years_country_dynamics"]:
            continue
        y, X = g.reer.to_numpy(), g[XS].to_numpy()
        W = np.c_[np.diff(X, axis=0), np.ones(len(g) - 1)]
        H = np.eye(len(W)) - W @ np.linalg.pinv(W)
        P.append((H @ np.diff(y), H @ y[:-1], H @ X[1:], len(W) - W.shape[1] - 1))
    th = th0.copy()
    for it in range(5000):
        A, c, phis = 0, 0, []
        for dy, yl, X, dof in P:
            ec = yl - X @ th
            f = (ec @ dy) / (ec @ ec)
            s2 = ((dy - f * ec) ** 2).sum() / dof
            A, c = A + f ** 2 / s2 * X.T @ X, c + f / s2 * X.T @ (f * yl - dy)
            phis.append(f)
        new = np.linalg.solve(A, c)
        done = np.abs(new - th).max() < 1e-8
        th = 0.5 * th + 0.5 * new
        if done:
            break
    # information for the long-run coefficients after concentrating out each phi_i
    I = 0
    for dy, yl, X, dof in P:
        ec = yl - X @ th
        f = (ec @ dy) / (ec @ ec)
        Xe = X - np.outer(ec, ec @ X) / (ec @ ec)
        I = I + f ** 2 / (((dy - f * ec) ** 2).sum() / dof) * Xe.T @ Xe
    return th, np.sqrt(np.diag(np.linalg.inv(I))), np.array(phis), it < 4999


def main():
    d = load()
    b, se, n, r2 = dols(d)
    gap = gaps(d, b)
    d.assign(gap=gap).to_csv(C.OUT / "c_gaps.csv", index=False)
    rng = np.random.default_rng(K["bootstrap"]["seed"])
    groups = [g for _, g in d.groupby("iso")]
    last = (d.iso == "IDN") & (d.year == K["sample"][1])
    Bb, Gb, path = [], [], []
    for _ in range(K["bootstrap"]["reps"]):
        s = pd.concat([groups[i].assign(u=j) for j, i in enumerate(rng.integers(0, len(groups), len(groups)))], ignore_index=True)
        bb = dols(s, "u")[0]
        gg = gaps(d, bb)
        Bb.append(bb), Gb.append(gg[last][0]), path.append(gg[d.iso == "IDN"])
    Bb = np.array(Bb)
    th, tse, phi, conv = pmg(d, b)
    fe = twoway(d, ["reer", *XS])
    b_fe = np.linalg.lstsq(fe[:, 1:], fe[:, 0], rcond=None)[0]
    loo = {i: dols(d[d.iso != i])[0] for i in d.iso.unique()}
    T = pd.DataFrame({"var": XS, "dols": b, "se": se, "lo": np.quantile(Bb, .05, 0), "hi": np.quantile(Bb, .95, 0), "fe": b_fe,
                      "pmg": th, "pmg_se": tse, "loo_min": np.min(list(loo.values()), 0), "loo_max": np.max(list(loo.values()), 0),
                      "expected": [K["expected_signs"][v] for v in XS], "scenario": [K["scenarios"][v] for v in XS]})
    T["effect"], T["eff_lo"], T["eff_hi"] = T.dols * T.scenario, np.minimum(T.lo * T.scenario, T.hi * T.scenario), np.maximum(T.lo * T.scenario, T.hi * T.scenario)
    T.to_csv(C.OUT / "c_coef.csv", index=False)
    p = d[d.iso == "IDN"][["year", "reer", *XS]].assign(gap=gap[d.iso == "IDN"], lo=np.quantile(path, .05, 0), hi=np.quantile(path, .95, 0), gap_pmg=gaps(d, th)[d.iso == "IDN"])
    p.to_csv(C.OUT / "c_indonesia.csv", index=False)
    # cointegration: residual t-bar against random walks sharing the panel's cross-country correlation
    stat = tbar(d, gap)
    r2g = np.random.default_rng(K["cointegration_test"]["seed"])
    Yw = d.pivot(index="year", columns="iso", values="reer")
    full = pd.read_csv(C.ST / "annual.csv").pivot(index="year", columns="iso", values="reer").loc[Yw.index, Yw.columns]
    dY = full.diff().dropna().to_numpy()
    dY = dY - dY.mean(0)
    sim = []
    for _ in range(K["cointegration_test"]["reps"]):
        W = pd.DataFrame(np.vstack([np.zeros(dY.shape[1]), dY[r2g.integers(0, len(dY), len(dY))]]).cumsum(0), index=Yw.index, columns=Yw.columns)
        z = d.assign(sim=[W.at[y, i] for y, i in zip(d.year, d.iso)])
        sim.append(tbar(z, gaps(z, dols(z, y="sim")[0], "sim")))
    # carry the 2025 gap to the latest month with fundamentals held at 2025
    m = pd.read_csv(C.ST / "reer_monthly.csv", parse_dates=["date"]).set_index("date")
    ch = 100 * np.log(m.iloc[-1] / m.loc[str(K["sample"][1])].mean())
    now = ch.IDN - ch.mean()
    # uncertainty in Indonesia's mean and the 2025 mean, added to that of the slopes
    gi, gy = gap[d.iso == "IDN"], gap[(d.year == K["sample"][1]) & (d.iso != "IDN")]
    rho = np.corrcoef(gi[1:], gi[:-1])[0, 1]
    se_i, se_y = gi.std(ddof=1) / np.sqrt(len(gi)) * np.sqrt((1 + rho) / (1 - rho)), gy.std(ddof=1) / np.sqrt(len(gy) + 1)
    wide = 1.645 * np.sqrt(np.var(Gb) + se_i ** 2 + se_y ** 2)
    ids = [i for i, q in d.groupby("iso") if len(q) >= K["min_years_country_dynamics"]]
    json.dump({"n_dols": n, "n_panel": len(d), "r2_within": r2, "countries": int(d.iso.nunique()), "tbar": stat, "p_coint": (1 + sum(s <= stat for s in sim)) / (len(sim) + 1),
               "tbar_crit10": float(np.quantile(sim, .1)), "phi_mean": float(phi.mean()), "phi": dict(zip(ids, phi.tolist())), "wide": float(wide), "se_country": float(se_i), "se_year": float(se_y), "first_year": d.groupby("iso").year.min().astype(int).to_dict(), "pmg_converged": bool(conv),
               "gap_2025": float(gap[last][0]), "gap_2025_lo": float(np.quantile(Gb, .05)), "gap_2025_hi": float(np.quantile(Gb, .95)),
               "gap_sd_panel": float(gap.std()), "gap_sd_idn": float(gap[d.iso == "IDN"].std()), "latest": str(m.index[-1].date()), "reer_change_latest": float(ch.IDN),
               "reer_change_rel": float(now), "gap_latest": float(gap[last][0] + now), "gap_latest_lo": float(np.quantile(Gb, .05) + now),
               "gap_latest_hi": float(np.quantile(Gb, .95) + now), "gap_pmg_2025": float(p.gap_pmg.iloc[-1]), "years": d.groupby("iso").size().to_dict()},
              open(C.OUT / "c_diag.json", "w"), indent=1)


if __name__ == "__main__":
    main()
