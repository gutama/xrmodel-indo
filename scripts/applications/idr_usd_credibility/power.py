"""Precision of the three primary tests, computed before estimation.

Prints dispersion only: no estimate from the actual data is computed or shown.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np

import base as Z
import block1_mix as B1
import block2_news as B2
import block3_gap as B3

d = B1.build(B1.load())
b = B1.B
e = d.dropna(subset=[f"y{b['primary']['h']}"])
def mde(scope):
    pl = B1.placebo(d, b["primary"]["h"], b["power"]["reps"], b["power"]["seed"], scope)
    q = np.quantile(pl, [.025, .2, .975])
    return float(pl.std()), float(q[2] - q[1])


(sd, all_), (_, prs) = mde("all"), mde("pressure")
m1 = {"rows": len(e), "countries": int(e.iso.nunique()), "pressure_months": int(e.P.sum()), "hikes": int((e.H > 0).sum()),
      "hikes_pressure_rising": int(((e.H > 0) & (e.P == 1) & (e.R == 1)).sum()), "hikes_pressure_steady": int(((e.H > 0) & (e.P == 1) & (e.R == 0)).sum()),
      "hikes_rising": int(((e.H > 0) & (e.R == 1)).sum()), "placebo_sd": sd, "mde80": all_, "mde80_pressure_only": prs, "max_mde": b["power"]["max_mde"]}
m1["proceed"] = m1["mde80"] <= m1["max_mde"]
X = B2.frame()
P = B2.placebos(X.to_numpy(), X.index)
E = B2.effects(X, B2.B["adverse"], P)
m2 = B2.pooled(E, P, B2.B["primary"]["h"], B2.B["seed"], null_only=True)
r = B3.compare(B3.load(), B3.B["add"], 500, B3.B["bootstrap"]["seed"])
m3 = {"n_panel": r["n_panel"], "countries": r["countries"], "sd_change": r["sd_change"], "mde80": 2.8 * r["sd_change"]}
out = {"block_1": m1, "block_2": m2, "block_3": m3}
(Z.OUT / "power.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
