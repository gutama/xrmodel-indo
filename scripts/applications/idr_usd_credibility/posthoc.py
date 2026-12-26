"""Checks added after the results were seen; labelled post hoc in the paper."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

import base as Z
import block2_news as B2

X = B2.frame()
Y, ix, H = X.to_numpy(), X.index, B2.H
A = pd.read_csv(Z.OUT / "b2_effects.csv")
ev = A[A.h == 1]
b0 = ix.searchsorted(pd.to_datetime(ev.base))
near = set(np.concatenate([np.arange(b - 5, b + 6) for b in b0]))
days = [b for b in range(ix.searchsorted(pd.Timestamp("2024-01-01")), len(ix) - 5) if b not in near]
E = np.array([Z.S4B.effect(Y, b, H)["anch"] for b in days])
rng = np.random.default_rng(31)
nine = b0[(ev.kind != "neutral").to_numpy()]
out = {"n_days": len(days)}
for j, h in enumerate(H):
    m = A[(A.h == h) & (A.kind != "neutral")].effect.mean()
    sim = np.array([rng.choice(E[:, j], len(nine), replace=False).mean() for _ in range(20000)])
    out[f"h{h}"] = {"mean_other_days": float(E[:, j].mean()), "excess": float(m - E[:, j].mean()), "p": Z.pval(m, sim)}
    early = np.mean([Z.S4B.effect(Y, b - 1, [h + 1])["anch"][0] for b in nine])
    out[f"h{h}"]["base_one_day_earlier"] = float(early)
out["day_before"] = float(np.mean([Z.S4B.effect(Y, b - 1, [1])["anch"][0] for b in nine]))
(Z.OUT / "posthoc.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
