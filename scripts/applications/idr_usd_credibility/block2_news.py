"""Block 2: the rupiah around credibility news. Positive = weaker rupiah."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

import base as Z

B = Z.CFG["block_2"]
H = B["horizons"]
HW = Z.S4B.B["pressure_match"]["half_width_sd"]


def placebos(Y, ix):
    pt = B["placebo_time"]
    lo = max(ix.searchsorted(pd.Timestamp(pt["start"])), Z.S4B.T0)
    P = [Z.S4B.effect(Y, b, H) for b in range(lo, ix.searchsorted(pd.Timestamp(pt["end"])), pt["step_days"])]
    return {"anch": np.array([p["t_an"] for p in P]), "sdid": np.array([p["t"] for p in P]), "pressure": np.array([p["pressure"] for p in P])}


def effects(X: pd.DataFrame, events: dict, pl: dict) -> pd.DataFrame:
    Y, ix = X.to_numpy(), X.index
    rows = []
    for k, m in events.items():
        b = ix.searchsorted(pd.Timestamp(m["base"]), side="right") - 1
        r = Z.S4B.effect(Y, b, H)
        near = np.abs(pl["pressure"] - r["pressure"]) <= HW
        for j, h in enumerate(H):
            s = r["sd"] * np.sqrt(h)
            t = pl["anch"][near, j]
            rows.append({"event": k, "date": m["date"], "kind": m.get("kind", "neutral"), "label": m["label"], "base": str(ix[b].date()), "h": h, "day": str(ix[b + h].date()),
                         "effect": r["anch"][j], "sdid": r["sdid"][j], "raw": Y[b + h, 0] - Y[b, 0], "sd": r["sd"], "pressure": r["pressure"], "n_matched": int(near.sum()),
                         "p": Z.pval(r["t_an"][j], t), "lo": r["anch"][j] - s * np.quantile(t, .95), "hi": r["anch"][j] - s * np.quantile(t, .05)})
    return pd.DataFrame(rows)


def pooled(E: pd.DataFrame, pl: dict, h: int, seed: int, col="effect", key="anch", null_only=False) -> dict:
    s = E[E.h == h]
    j = H.index(h)
    rng = np.random.default_rng(seed)
    sim = np.mean([rng.choice(pl[key][np.abs(pl["pressure"] - q) <= HW, j], B["draws"]) * sd * np.sqrt(h) for q, sd in zip(s.pressure, s.sd)], axis=0)
    c = np.quantile(sim, [.025, .975])
    out = {"h": h, "n": len(s), "critical": float(c[1]), "mde80": float(c[1] - np.quantile(sim, .2)), "placebo_mean": float(sim.mean())}
    if null_only:
        return out
    m = float(s[col].mean())
    return {**out, "mean": m, "sum": float(s[col].sum()), "raw": float(s.raw.mean()), "p": Z.pval(m, sim), "lo": m - float(np.quantile(sim, .95)), "hi": m - float(np.quantile(sim, .05))}


def frame():
    return Z.fx()[["IDR", *Z.S4B.DON]].dropna()


def main():
    X = frame()
    pl = placebos(X.to_numpy(), X.index)
    A, N = effects(X, B["adverse"], pl), effects(X, B["neutral"], pl)
    pd.concat([A, N]).to_csv(Z.OUT / "b2_effects.csv", index=False)
    rows = []
    for h in H:
        rows.append({"group": "adverse", **pooled(A, pl, h, B["seed"])})
        rows.append({"group": "adverse, SDID", **pooled(A, pl, h, B["seed"], "sdid", "sdid")})
        for k in ("exit", "msci", "rating"):
            rows.append({"group": k, **pooled(A[A.kind == k], pl, h, B["seed"])})
        rows.append({"group": "neutral", **pooled(N, pl, h, B["seed"])})
        for k in B["adverse"]:
            rows.append({"group": f"without {k}", **pooled(A[A.event != k], pl, h, B["seed"])})
    pd.DataFrame(rows).to_csv(Z.OUT / "b2_pooled.csv", index=False)
    j = pd.read_csv(Z.ST / "jkse.csv", parse_dates=["date"]).set_index("date").close
    r = 100 * np.log(j).diff().dropna()
    sd = r["2010":"2023"].std()
    S = [{"event": k, "label": m["label"], "day": str(r.index[r.index.searchsorted(pd.Timestamp(m["base"]), side="right")].date()),
          "ret": r.iloc[r.index.searchsorted(pd.Timestamp(m["base"]), side="right")]} for k, m in B["adverse"].items()]
    pd.DataFrame(S).assign(sd=sd).to_csv(Z.OUT / "b2_equity.csv", index=False)


if __name__ == "__main__":
    main()
