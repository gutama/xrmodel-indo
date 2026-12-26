"""Block B: did the measures aimed at the rupiah strengthen it?

Synthetic difference-in-differences against twelve currencies quoted at the
same fixing. Effects are 100 x log rupiah per dollar: negative = stronger.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

import common as C

B = C.CFG["block_b"]
DON = C.CFG["data"]["donors"]
T0 = B["pre_days"]


def effect(Y: np.ndarray, base: int, steps, unit: int = 0) -> dict:
    """Column 0 is the rupiah. ``base`` is the baseline row, steps the days after it."""
    d = [j for j in range(1, Y.shape[1]) if j != unit]
    pre = slice(base - T0 + 1, base + 1)
    r = C.sdid(Y[pre, unit], Y[pre][:, d], Y[base + np.array(steps), unit], Y[base + np.array(steps)][:, d])
    q = r["sd"] * np.sqrt(np.array(steps))
    k = B["pressure_match"]["lookback_days"]
    rel = Y[:, unit] - Y[:, d].mean(1)
    r.update(t=r["sdid"] / q, t_sc=r["sc"] / q, t_an=r["anch"] / q, pressure=(rel[base] - rel[base - k]) / (r["sd"] * np.sqrt(k)))
    return r


def pvals(t: float, pl: np.ndarray) -> tuple[float, float]:
    n = len(pl)
    return (1 + (pl <= t).sum()) / (n + 1), (1 + (np.abs(pl) >= abs(t)).sum()) / (n + 1)


def run(X: pd.DataFrame, measures: dict, packages: dict) -> dict:
    X = X[["IDR", *DON]].dropna()
    Y, ix = X.to_numpy(), X.index
    H = B["horizons"]
    base = {k: ix.searchsorted(pd.Timestamp(m["date"])) - 1 for k, m in measures.items()}
    order = sorted(base, key=base.get)
    pt = B["placebo_time"]
    first = min(base.values())
    lo = max(ix.searchsorted(pd.Timestamp(pt["start"])), T0)
    grid = [b for b in range(lo, ix.searchsorted(pd.Timestamp(pt["end"])), pt["step_days"]) if b + max(H) <= first]
    P = [effect(Y, b, H) for b in grid]
    pt_t, pt_sc, pt_an = (np.array([p[k] for p in P]) for k in ("t", "t_sc", "t_an"))
    pp = np.array([p["pressure"] for p in P])
    rows, weights = [], {}
    for i, k in enumerate(order):
        nxt = base[order[i + 1]] if i + 1 < len(order) else len(ix) - 1
        ok = [h for h in H if base[k] + h <= nxt]
        r = effect(Y, base[k], ok)
        weights[k] = dict(zip(DON, r["w"].round(4)))
        near = np.abs(pp - r["pressure"]) <= B["pressure_match"]["half_width_sd"]
        space = [effect(Y, base[k], ok, u)["t"] for u in range(1, Y.shape[1])]
        for j, h in enumerate(ok):
            a = H.index(h)
            p1, p2 = pvals(r["t"][j], pt_t[near, a])
            rows.append({"measure": k, "kind": measures[k]["kind"], "date": measures[k]["date"], "baseline": str(ix[base[k]].date()),
                         "h": h, "day": str(ix[base[k] + h].date()), "effect": r["sdid"][j], "sc": r["sc"][j], "sd": r["sd"], "t": r["t"][j],
                         "raw_move": Y[base[k] + h, 0] - Y[base[k], 0], "pressure": r["pressure"], "n_matched": int(near.sum()),
                         "p_app": p1, "p_two": p2, "p_app_all": pvals(r["t"][j], pt_t[:, a])[0],
                         "p_app_sc": pvals(r["t_sc"][j], pt_sc[near, a])[0], "p_space": pvals(r["t"][j], np.array(space)[:, j])[0],
                         "lo": r["sdid"][j] - r["sd"] * np.sqrt(h) * np.quantile(pt_t[near, a], .95),
                         "hi": r["sdid"][j] - r["sd"] * np.sqrt(h) * np.quantile(pt_t[near, a], .05),
                         "critical": -r["sd"] * np.sqrt(h) * np.quantile(pt_t[near, a], .05),
                         # effect needed for 80% power in the 5% one-sided test
                         "mde80": r["sd"] * np.sqrt(h) * (np.quantile(pt_t[near, a], .8) - np.quantile(pt_t[near, a], .05)),
                         # same donor weights, measured from the baseline fixing (added after review)
                         "anch": r["anch"][j], "p_anch": pvals(r["t_an"][j], pt_an[near, a])[0],
                         "anch_lo": r["anch"][j] - r["sd"] * np.sqrt(h) * np.quantile(pt_an[near, a], .95),
                         "anch_hi": r["anch"][j] - r["sd"] * np.sqrt(h) * np.quantile(pt_an[near, a], .05)})
    E = pd.DataFrame(rows)
    head = E[E.h <= B["headline_horizon"]].groupby("measure").h.idxmax()
    E["headline"], E["p_holm"] = False, np.nan
    E.loc[head, "headline"] = True
    E.loc[head, "p_holm"] = C.holm(E.loc[head, "p_app"].to_numpy())
    # pooled: average studentised effect against averages of random placebo sets
    rng = np.random.default_rng(B["pooled"]["seed"])
    pool = []
    corr = {h: {"sdid": float(np.corrcoef(pp, pt_t[:, a])[0, 1]), "anch": float(np.corrcoef(pp, pt_an[:, a])[0, 1])} for a, h in enumerate(H)}
    for g, kinds in B["pooled"]["groups"].items():
        for h in B["pooled"]["horizons"]:
            s = E[(E.h == h) & E.kind.isin(kinds)]
            if len(s) < 2:
                continue
            sets = [np.flatnonzero(np.abs(pp - q) <= B["pressure_match"]["half_width_sd"]) for q in s.pressure]
            sim = np.mean([rng.choice(pt_t[c, H.index(h)], B["pooled"]["draws"]) for c in sets], axis=0)
            sime = np.mean([rng.choice(pt_t[c, H.index(h)], B["pooled"]["draws"]) * sd * np.sqrt(h) for c, sd in zip(sets, s.sd)], axis=0)
            an = np.mean([rng.choice(pt_an[c, H.index(h)], B["pooled"]["draws"]) * sd * np.sqrt(h) for c, sd in zip(sets, s.sd)], axis=0)
            p1, p2 = pvals(s.t.mean(), sim)
            pool.append({"group": g, "h": h, "n": len(s), "effect": s.effect.mean(), "t": s.t.mean(), "p_app": p1, "p_two": p2,
                         "lo": s.effect.mean() - np.quantile(sime, .95), "hi": s.effect.mean() - np.quantile(sime, .05),
                         "anch": s.anch.mean(), "anch_lo": s.anch.mean() - np.quantile(an, .95), "anch_hi": s.anch.mean() - np.quantile(an, .05), "p_anch": pvals(s.anch.mean(), an)[0]})
    pk = []
    for k, m in packages.items():
        b0, last = ix.searchsorted(pd.Timestamp(m["first"])) - 1, ix.searchsorted(pd.Timestamp(m["last"])) - 1
        for h in (20, 60):
            n = last - b0 + h
            r = effect(Y, b0, [n])
            pl = [effect(Y, b, [n]) for b in grid if b + n <= first]
            t, q = np.array([p["t"][0] for p in pl]), np.array([p["pressure"] for p in pl])
            near = np.abs(q - r["pressure"]) <= B["pressure_match"]["half_width_sd"]
            p1, p2 = pvals(r["t"][0], t[near])
            s = r["sd"] * np.sqrt(n)
            pk.append({"package": k, "after_last": h, "days": n, "day": str(ix[b0 + n].date()), "effect": r["sdid"][0], "sc": r["sc"][0],
                       "raw_move": Y[b0 + n, 0] - Y[b0, 0], "p_app": p1, "p_two": p2, "n_matched": int(near.sum()),
                       "lo": r["sdid"][0] - s * np.quantile(t[near], .95), "hi": r["sdid"][0] - s * np.quantile(t[near], .05)})
    # daily gap paths for the figure: rupiah minus SDID-weighted donors from the baseline
    paths = {}
    for k in order:
        b0 = base[k]
        w = np.array(list(weights[k].values()))
        gap = Y[:, 0] - Y[:, 1:] @ w
        seg = slice(b0 - 40, min(b0 + 61, len(ix)))
        paths[k] = pd.Series(gap[seg] - gap[b0], index=np.arange(seg.start, seg.stop) - b0)
    pb = pd.DataFrame(pt_t, columns=[f"t{h}" for h in H], index=ix[grid]).assign(pressure=pp, sd=[p["sd"] for p in P])
    return {"effects": E, "pooled": pd.DataFrame(pool), "packages": pd.DataFrame(pk), "paths": pd.DataFrame(paths),
            "placebos": pb, "weights": weights, "corr": corr}


def main():
    r = run(C.fx(), B["measures"], B["packages"])
    for k in ("effects", "pooled", "packages"):
        r[k].to_csv(C.OUT / f"b_{k}.csv", index=False)
    r["paths"].to_csv(C.OUT / "b_paths.csv", index_label="day")
    r["placebos"].to_csv(C.OUT / "b_placebos.csv", index_label="date")
    json.dump(r["corr"], open(C.OUT / "b_corr.json", "w"), indent=1)
    json.dump(r["weights"], open(C.OUT / "b_weights.json", "w"), indent=1)


if __name__ == "__main__":
    main()
