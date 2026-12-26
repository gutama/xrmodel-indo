"""Block 3: do institutions account for the rupiah's estimated undervaluation?"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

import base as Z

B = Z.CFG["block_3"]
K = Z.S4C


def load() -> pd.DataFrame:
    d = pd.read_csv(Z.ST / "annual_raw.csv").sort_values(["iso", "year"]).reset_index(drop=True)
    g = d.groupby("iso")
    for v in ("ge", "rq", "rl", "cc"):        # the indicators were biennial before 2002
        d[v] = 100 * g[v].transform(lambda s: s.interpolate(limit_area="inside"))
    d["wgi"] = d[["ge", "rq", "rl", "cc"]].mean(axis=1)
    d["claims"] = 100 * d.claims / d.ngdp
    for v in ("nfa", "debt", "open", "ge", "wgi", "claims", "rev", "bal"):
        d[f"{v}_l1"] = g[v].shift(1) if v not in ("wgi", "claims", "ge") else d.groupby("iso")[v].shift(1)
    return d[d.year.between(*B["sample"])].reset_index(drop=True)


def use(xs):
    K.XS[:] = list(xs)


def gap(d, b, xs):
    use(xs)
    g = K.gaps(d, b)
    return g[(d.iso == "IDN").to_numpy()]


def coef(d, xs, unit="iso"):
    use(xs)
    return K.dols(d, unit)


def compare(d: pd.DataFrame, add: list, reps: int, seed: int) -> dict:
    base, aug = B["base"], B["base"] + list(add)
    d = d.dropna(subset=["reer", *aug])[["iso", "year", "reer", *aug]].reset_index(drop=True)
    b0, b1 = coef(d, base), coef(d, aug)
    g0, g1 = gap(d, b0[0], base), gap(d, b1[0], aug)
    rng = np.random.default_rng(seed)
    grp = [g for _, g in d.groupby("iso")]
    D, G0, G1, C1 = [], [], [], []
    for _ in range(reps):
        s = pd.concat([grp[i].assign(u=j) for j, i in enumerate(rng.integers(0, len(grp), len(grp)))], ignore_index=True)
        c0, c1 = coef(s, base, "u")[0], coef(s, aug, "u")[0]
        x0, x1 = gap(d, c0, base)[-1], gap(d, c1, aug)[-1]
        D.append(x1 - x0), G0.append(x0), G1.append(x1), C1.append(c1)
    out = {"n_panel": len(d), "n_dols": b1[2], "countries": int(d.iso.nunique()), "gap_base": g0[-1], "gap_aug": g1[-1], "change": g1[-1] - g0[-1],
           "years": d[d.iso == "IDN"].year.tolist(), "path_base": g0.tolist(), "path_aug": g1.tolist(), "vars": aug, "coef": b1[0].tolist(), "se": b1[1].tolist()}
    if reps:
        D, C1 = np.array(D), np.array(C1)
        out |= {"sd_change": float(D.std()), "p": Z.pval(0.0, D), "lo": float(np.quantile(D, .05)), "hi": float(np.quantile(D, .95)),
                "aug_lo": float(np.quantile(G1, .05)), "aug_hi": float(np.quantile(G1, .95)), "base_lo": float(np.quantile(G0, .05)), "base_hi": float(np.quantile(G0, .95)),
                "coef_lo": np.quantile(C1, .05, 0).tolist(), "coef_hi": np.quantile(C1, .95, 0).tolist()}
    return out


def main():
    d = load()
    R = {"primary": compare(d, B["add"], B["bootstrap"]["reps"], B["bootstrap"]["seed"])}
    for k, o in B["variants"].items():
        R[k] = compare(d[~d.iso.isin(o.get("drop", []))], o["add"], 0, 0)
    json.dump(R, open(Z.OUT / "b3.json", "w"), indent=1)


if __name__ == "__main__":
    main()
