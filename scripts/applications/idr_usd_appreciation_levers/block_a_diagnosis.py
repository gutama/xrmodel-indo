"""Block A: split the rupiah's fall into dollar, emerging-market and own parts."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

import common as C

A = C.CFG["block_a"]


def factors(R: pd.DataFrame) -> pd.DataFrame:
    usd = R[C.CFG["data"]["majors"]].mean(axis=1)
    return pd.DataFrame({"usd": usd, "em": R[C.CFG["data"]["donors"]].mean(axis=1)})


def design(F: pd.DataFrame, g: float) -> pd.DataFrame:
    """Dollar factor and the emerging-market factor net of the dollar, plus lags."""
    X = pd.DataFrame({"usd": F.usd, "em": F.em - g * F.usd})
    for k in range(1, A["lags"] + 1):
        X[f"usd_l{k}"], X[f"em_l{k}"] = X.usd.shift(k), X.em.shift(k)
    return X


def fit(R, F, start, end, idx=None):
    f, r = F.loc[start:end], R.IDR.loc[start:end]
    g = np.polyfit(f.usd, f.em, 1)[0]
    D = design(F, g)
    X = D.loc[start:end].dropna()
    y = r.loc[X.index].to_numpy()
    M = np.c_[np.ones(len(X)), X.to_numpy()]
    if idx is not None:
        idx = idx[idx < len(y)]
        y, M = y[idx], M[idx]
    return g, D, np.linalg.lstsq(M, y, rcond=None)[0], M, y


def split(R, D, b, start) -> pd.DataFrame:
    X = D.loc[start:].iloc[1:]
    usd = X[[c for c in X if c.startswith("usd")]].to_numpy() @ b[1:][[c.startswith("usd") for c in X]]
    em = X[[c for c in X if c.startswith("em")]].to_numpy() @ b[1:][[c.startswith("em") for c in X]]
    r = R.IDR.loc[X.index]
    return pd.DataFrame({"total": r, "dollar": usd, "em": em, "own": r - usd - em}, index=X.index)


def main():
    R = C.fx().diff().iloc[1:]
    F = factors(R)
    s0 = A["split_from"]
    g, D, b, M, y = fit(R, F, *A["beta_window"])
    S = split(R, D, b, s0)
    S.cumsum().to_csv(C.OUT / "a_path.csv")
    spans = {"2024": ("2024", "2024"), "2025": ("2025", "2025"), "2026": ("2026", "2026"), "2024-26": ("2024", "2026")}
    rng = np.random.default_rng(A["bootstrap"]["seed"])
    L, n = A["bootstrap"]["block_days"], len(y)
    draws = {k: [] for k in spans}
    for _ in range(A["bootstrap"]["reps"]):
        idx = (rng.integers(0, n - L + 1, n // L + 1)[:, None] + np.arange(L)).ravel()[:n]
        bb = np.linalg.lstsq(M[idx], y[idx], rcond=None)[0]
        Z = split(R, D, bb, s0)
        for k, (a, z) in spans.items():
            draws[k].append(Z.own.loc[a:z].sum())
    rows = []
    # chance range for "own": sum over windows of the same length before the split
    e = y - M @ b
    for k, (a, z) in spans.items():
        t = S.loc[a:z].sum()
        m = len(S.loc[a:z])
        roll = np.convolve(e, np.ones(m), "valid") if m < n else np.array([np.nan])
        rows.append({"span": k, **t, "own_lo": np.quantile(draws[k], .05), "own_hi": np.quantile(draws[k], .95),
                     "days": m, "own_sd_iid": e.std(ddof=5) * np.sqrt(m), "share_larger_pre": float(np.mean(roll >= t.own - m * b[0]))})
    pd.DataFrame(rows).to_csv(C.OUT / "a_split.csv", index=False)
    alt = []
    for name, st in A["alternatives"].items():
        g2, D2, b2, _, _ = fit(R, F, st, A["beta_window"][1])
        alt.append({"variant": name, **split(R, D2, b2, s0).loc["2024":"2026"].sum()})
    pd.DataFrame(alt).to_csv(C.OUT / "a_alt.csv", index=False)
    # the same split for each peer: is the rupiah's own part unusual?
    peers = []
    for c in ["IDR", *C.CFG["data"]["donors"]]:
        others = [d for d in C.CFG["data"]["donors"] if d != c]
        F2 = pd.DataFrame({"usd": F.usd, "em": R[others].mean(axis=1)})
        R2 = R.assign(IDR=R[c])
        _, D2, b2, _, _ = fit(R2, F2, *A["beta_window"])
        peers.append({"currency": c, **split(R2, D2, b2, s0).loc["2024":"2026"].sum()})
    pd.DataFrame(peers).to_csv(C.OUT / "a_peers.csv", index=False)
    # monthly link of the own part to domestic variables (descriptive)
    _, Dm, bm, _, _ = fit(R, F, *A["beta_window"])
    own = split(R, Dm, bm, "2010-01-04").own.resample("MS").sum()
    m = pd.read_csv(C.ST / "monthly.csv", parse_dates=["date"]).set_index("date")
    spl = m.bi_rate - np.where(m.index < "2016-08-01", 1.25, 0)
    X = pd.DataFrame({"cds": 10 * np.log(m.cds).diff(), "gap": (spl - m.effr).diff(),
                      "ctot": 100 * np.log(m.ctot).diff(), "brent": 10 * np.log(m.brent).diff()})
    J = pd.concat([own.rename("own"), X], axis=1).loc[A["link_window"][0]:A["link_window"][1]].dropna()
    link = []
    for name, cols in {"all": list(X), "no_cds": ["gap", "ctot", "brent"], "cds_only": ["cds"]}.items():
        bb, se, r2 = C.nw_ols(J.own.to_numpy(), np.c_[np.ones(len(J)), J[cols]], 3)
        link += [{"model": name, "var": v, "b": bb[i + 1], "se": se[i + 1], "r2": r2, "n": len(J),
                  "first": str(J.index[0].date()), "last": str(J.index[-1].date())} for i, v in enumerate(cols)]
    pd.DataFrame(link).to_csv(C.OUT / "a_link.csv", index=False)
    bse = C.nw_ols(y, M, 5)
    json.dump({"names": ["const", *D.columns], "beta": b.tolist(), "se": bse[1].tolist(), "r2": bse[2], "em_on_usd": g, "n": n,
               "last": str(S.index[-1].date())}, open(C.OUT / "a_diag.json", "w"), indent=1)


if __name__ == "__main__":
    main()
