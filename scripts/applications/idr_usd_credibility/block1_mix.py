"""Block 1: what follows a rate increase, by policy mix?

Panel local projections with country and month effects. Positive = weaker currency.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

import base as Z

B = Z.CFG["block_1"]


def build(p: pd.DataFrame, opt: dict | None = None) -> pd.DataFrame:
    o = {"pct_gdp": B["rising"]["pct_gdp"], "sd": B["pressure"]["sd"], "start": B["sample_start"], "drop": [], "mix": "claims", "size": False, **(opt or {})}
    p = p[~p.iso.isin(o["drop"])].sort_values(["iso", "date"]).reset_index(drop=True)
    g = p.groupby("iso")
    p["s"] = 100 * np.log(p.fx)
    for k in (1, 3, 12):
        p[f"dep{k}"] = g.s.shift(1) - g.s.shift(1 + k)
    k = B["pressure"]["months"]
    q = p.s - g.s.shift(k)
    rel = q - q.groupby(p.date).transform("median")
    hit = (rel >= o["sd"] * rel.groupby(p.iso).transform("std")).astype(float).where(rel.notna())
    p["P"] = sum(hit.groupby(p.iso).shift(j).fillna(0) for j in range(1, B["pressure"]["memory"] + 1)).clip(upper=1)
    dr = g.rate.diff()
    p["H"] = (dr >= B["min_hike"] - 1e-9).astype(float)
    if o["size"]:
        p["H"] = dr.clip(lower=0, upper=2)
    p.loc[dr.isna(), "H"] = np.nan
    if o["mix"] == "m0":
        x = 100 * np.log(p.m0.where(p.m0 > 0)) - 100 * np.log(g.m0.shift(12).where(lambda v: v > 0))
        p["mix"] = x - x.groupby(p.iso).transform("median")
        p["R"] = (p["mix"] > 0).astype(float).where(p["mix"].notna())
    else:
        p["mix"] = 100 * (p.claims - g.claims.shift(B["rising"]["months"])) / p.gdp
        p["R"] = (p["mix"] > o["pct_gdp"]).astype(float).where(p["mix"].notna())
    p["infl_l1"], p["rate_l1"] = g.infl.shift(1), g.rate.shift(1)
    for h in B["horizons"]:
        p[f"y{h}"] = g.s.shift(-h) - g.s.shift(1)
    return p[p.date >= pd.Timestamp(o["start"])].dropna(subset=["H", "R", "P", *B["controls"]]).reset_index(drop=True)


def cells(d: pd.DataFrame, H=None, R=None, scope="all") -> np.ndarray:
    """Contrast (hike x rising) first, hike second; over all months or under pressure only."""
    H, R, P = d.H.to_numpy() if H is None else H, d.R.to_numpy() if R is None else R, d.P.to_numpy()
    if scope == "all":
        return np.c_[H * R, H, H * P, P * R, P, R]
    return np.c_[H * P * R, H * P, H * (1 - P) * R, H * (1 - P), P * R, P, R]


def dummies(d):
    return np.c_[pd.get_dummies(d.iso).to_numpy(float), pd.get_dummies(d.date).to_numpy(float)[:, 1:], d[B["controls"]].to_numpy(float)]


def basis(A):
    u, s, _ = np.linalg.svd(A, full_matrices=False)
    return u[:, s > 1e-9 * s[0]]


def fit(d: pd.DataFrame, h: int, reps: int, seed: int, scope="all") -> dict:
    e = d.dropna(subset=[f"y{h}"]).reset_index(drop=True)
    y, X = e[f"y{h}"].to_numpy(), cells(e, scope=scope)
    Q0 = basis(dummies(e))
    r = lambda M, Q: M - Q @ (Q.T @ M)
    Xr, yr = r(X, Q0), r(y, Q0)
    b = np.linalg.lstsq(Xr, yr, rcond=None)[0]
    u = yr - Xr @ b
    ids = pd.factorize(e.iso)[0]
    G = ids.max() + 1
    XX = np.linalg.pinv(Xr.T @ Xr)
    sc = np.zeros((G, X.shape[1]))
    np.add.at(sc, ids, Xr * u[:, None])
    V = XX @ sc.T @ sc @ XX * G / (G - 1)
    # restricted wild cluster bootstrap for the first coefficient
    Q1 = basis(np.c_[Q0, Xr[:, 1:]])
    x, u0 = r(X[:, 0], Q1), r(y, Q1)
    xx = x @ x
    th = x @ u0 / xx
    se = np.sqrt(G / (G - 1)) * np.sqrt((np.bincount(ids, x * (u0 - x * th), G) ** 2).sum()) / xx
    rng = np.random.default_rng(seed)
    t = []
    for _ in range(max(1, reps // 500 + (reps % 500 > 0))) if reps else ():
        ys = u0[:, None] * rng.choice([-1.0, 1.0], size=(G, 500))[ids]
        ths = x @ ys / xx
        us = r(ys, Q1) - np.outer(x, ths)
        s = np.zeros((G, 500))
        np.add.at(s, ids, x[:, None] * us)
        t.append(ths / (np.sqrt(G / (G - 1)) * np.sqrt((s ** 2).sum(0)) / xx))
    k = (e.H > 0) & ((e.P == 1) | (scope == "all"))
    out = {"scope": scope, "h": h, "n": len(e), "clusters": int(G), "theta": th, "se": se, "hike_steady": b[1], "hike_steady_se": np.sqrt(V[1, 1]), "hike_rising": b[0] + b[1],
           "hike_rising_se": np.sqrt(V[0, 0] + V[1, 1] + 2 * V[0, 1]),
           "n_rising": int((k & (e.R == 1)).sum()), "n_steady": int((k & (e.R == 0)).sum()), "c_rising": int(e.iso[k & (e.R == 1)].nunique())}
    if reps:
        t = np.concatenate(t)[:reps]
        q = np.quantile(np.abs(t), .9)
        out |= {"p": float((1 + (np.abs(t) >= abs(th / se)).sum()) / (len(t) + 1)), "lo": th - q * se, "hi": th + q * se}
    return out


def placebo(d: pd.DataFrame, h: int, reps: int, seed: int, scope="all") -> np.ndarray:
    """Contrast after shifting each country's (hike, mix) history by a random number of months."""
    e = d.dropna(subset=[f"y{h}"]).reset_index(drop=True)
    Q0 = basis(dummies(e))
    y = e[f"y{h}"].to_numpy()
    yr = y - Q0 @ (Q0.T @ y)
    rng = np.random.default_rng(seed)
    G = list(e.groupby("iso").indices.values())
    H0, R0 = e.H.to_numpy(), e.R.to_numpy()
    out = []
    for _ in range(reps):
        H, R = H0.copy(), R0.copy()
        for i in G:
            k = rng.integers(12, max(13, len(i) - 12))
            H[i], R[i] = np.roll(H0[i], k), np.roll(R0[i], k)
        X = cells(e, H, R, scope)
        X = X - Q0 @ (Q0.T @ X)
        out.append(np.linalg.lstsq(X, yr, rcond=None)[0][0])
    return np.array(out)


def load() -> pd.DataFrame:
    return pd.read_csv(Z.ST / "monthly_panel.csv", parse_dates=["date"])


def main():
    p = load()
    d = build(p)
    w = B["wild"]
    pd.DataFrame([fit(d, h, w["reps"], w["seed"], s) for s in ("all", "pressure") for h in B["horizons"]]).to_csv(Z.OUT / "b1_main.csv", index=False)
    h = B["primary"]["h"]
    V = [{"variant": k, **fit(build(p, o), h, w["reps"], w["seed"])} for k, o in B["variants"].items()]
    pd.DataFrame(V).to_csv(Z.OUT / "b1_variants.csv", index=False)
    loo = [{"dropped": i, "theta": fit(d[d.iso != i], h, 0, 0)["theta"]} for i in d.iso.unique()]
    pd.DataFrame(loo).to_csv(Z.OUT / "b1_loo.csv", index=False)
    pl = placebo(d, h, B["power"]["reps"], B["power"]["seed"])
    main_ = fit(d, h, 0, 0)["theta"]
    json.dump({"p_shift": Z.pval(main_, pl), "shift_sd": float(pl.std())}, open(Z.OUT / "b1_shift.json", "w"))
    i = d[(d.iso == "IDN") & (d.date >= "2025-01-01")]
    i[["date", "H", "P", "R", "mix", "rate"]].to_csv(Z.OUT / "b1_indonesia.csv", index=False)
    d[d.H > 0][["iso", "date", "P", "R", "mix", *[f"y{k}" for k in B["horizons"]]]].to_csv(Z.OUT / "b1_episodes.csv", index=False)


if __name__ == "__main__":
    main()
