"""
Block C: state-dependent local projections (Ramey-Zubairy 2018 saturated
specification; Auerbach-Gorodnichenko 2012 logistic state weight).

Shock: JK policy shock per one standard deviation, information shock as a
contemporaneous control. Two state variables, one regression each:
  * foreign_era: 1 in the high foreign-ownership era 2010M1-2020M2 (KB);
  * reserve_cover: AG logistic weight, 1 when reserve cover (reserves over
    monthly imports, trailing 12-month mean, lagged one month) is thin.

Writes outputs/c_state_lp.csv, outputs/c_state_diff.csv (regime difference
with its own HAC SE) and outputs/c_state_diag.json.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import common as C  # noqa: E402
from common import lib  # noqa: E402


def states(df: pd.DataFrame, cfg: dict) -> dict[str, pd.Series]:
    st = cfg["block_c"]["states"]
    out = {}
    fe = st["foreign_era"]
    out["foreign_era"] = pd.Series(
        ((df.index >= fe["high_start"] + "-01") & (df.index <= fe["high_end"] + "-01")).astype(float),
        index=df.index)
    rc = st["reserve_cover"]
    full = C.monthly(cfg, start="2004-01")
    cover = np.exp(full["reserves"] / 100) * 1e6 / np.exp(full["imports"] / 100)   # months
    sm = cover.rolling(rc["smoothing_months"]).mean().shift(1)
    sm = sm.loc[df.index]
    z = (sm - sm.median()) / sm.std()
    out["reserve_cover"] = np.exp(-rc["gamma"] * z) / (1 + np.exp(-rc["gamma"] * z))   # 1 = thin cover
    out["_cover_smoothed"] = sm
    return out


def regime_difference(data, shock, state, extra, horizon, lags, responses) -> pd.DataFrame:
    """beta_R - beta_E with its own HAC (NW h+1) standard error.

    Rebuilds the lib.state_dependent_lp_irf design (interacted controls,
    extra controls appended to the lag block and interacted too) and reads
    the F*shock coefficient, whose SE the library does not report.
    """
    import statsmodels.api as sm

    d = data.copy()
    T = len(d)
    Z = np.column_stack([d.shift(j + 1).values for j in range(lags)] + [extra.values])
    F, s_ = state.values, shock.values
    X = np.column_stack([F, s_, F * s_, Z, F[:, None] * Z])[lags:]
    rows = []
    for h in range(horizon + 1):
        for v in responses:
            y = d[v].shift(-h).values[lags:]
            ok = ~np.isnan(y) & ~np.isnan(X).any(axis=1)
            r = sm.OLS(y[ok], sm.add_constant(X[ok], has_constant="add")).fit(
                cov_type="HAC", cov_kwds={"maxlags": h + 1})
            rows.append({"variable": v, "h": h, "diff": r.params[3], "se": r.bse[3],
                         "t": r.tvalues[3], "n": int(ok.sum())})
    assert T > lags
    return pd.DataFrame(rows)


def run(cfg: dict) -> dict:
    c, lp = cfg["block_c"], cfg["lp"]
    H, ci = lp["horizon"], tuple(lp["credible_intervals"])
    df = C.monthly(cfg)
    base = df[lp["controls"]].dropna()
    mp = df[c["shock"]] / df[c["shock"]].std()
    cbi = df[c["info_shock"]] / df[c["info_shock"]].std()
    st = states(df, cfg)
    tabs, diffs, diag = [], [], {}
    for name, spec in cfg["block_c"]["states"].items():
        s = st[name].loc[base.index]
        with warnings.catch_warnings(record=True) as wlist:
            warnings.simplefilter("always")
            irf = lib.state_dependent_lp_irf(
                base, mp.loc[base.index], s, horizon=H, lags=c["lags"],
                state_names=tuple(spec["names"]), response_vars=c["outcomes"],
                shock_name="mp", extra_controls=cbi.loc[base.index].to_frame(),
                credible_intervals=ci, interact_controls=True)
        tabs.append(C.irf_to_long(irf, "C", name, {"lags": c["lags"]}))
        dif = regime_difference(base, mp.loc[base.index], s, cbi.loc[base.index].to_frame(), H,
                                c["lags"], c["outcomes"])
        dif.insert(0, "spec", name)
        diffs.append(dif)
        # check: same point estimate as the library's beta_R - beta_E
        gap = irf.median[:, :, 1] - irf.median[:, :, 0]
        mine = dif.pivot(index="h", columns="variable", values="diff")[c["outcomes"]].values
        assert np.allclose(gap, mine, atol=1e-8), "regime difference does not match lib"
        diag[name] = {
            "share_state1": float(s.mean()),
            "months_state1_gt_half": int((s > 0.5).sum()),
            "n_unidentified_cells": int(irf.metadata.get("n_unidentified_cells", 0)),
            "warnings": [str(w.message)[:200] for w in wlist],
        }
    diag["reserve_cover_months"] = {
        "median": float(st["_cover_smoothed"].median()),
        "min": float(st["_cover_smoothed"].min()), "max": float(st["_cover_smoothed"].max()),
    }
    long = pd.concat(tabs, ignore_index=True)
    C.OUT.mkdir(parents=True, exist_ok=True)
    long.to_csv(C.OUT / "c_state_lp.csv", index=False)
    pd.concat(diffs, ignore_index=True).to_csv(C.OUT / "c_state_diff.csv", index=False)
    pd.DataFrame({k: v for k, v in st.items()}).to_csv(C.OUT / "c_states.csv")
    C.write_json(C.OUT / "c_state_diag.json", diag)
    return diag


if __name__ == "__main__":
    import json
    cfg = C.load_config()
    print(json.dumps(run(cfg), indent=1, default=float))
    L = pd.read_csv(C.OUT / "c_state_lp.csv")
    for (spec, sh, v), t in L.groupby(["spec", "shock", "variable"], sort=False):
        t = t.set_index("h").loc[[0, 1, 3, 6, 12, 18, 24]]
        print(f"{spec:<14}{sh:<20}{v:<9}", " ".join(f"{m:+6.2f}[{a:+.2f},{b:+.2f}]" for m, a, b in zip(t["median"], t.lo90, t.hi90)))
    D = pd.read_csv(C.OUT / "c_state_diff.csv")
    for (spec, v), t in D.groupby(["spec", "variable"], sort=False):
        t = t.set_index("h").loc[[0, 1, 3, 6, 12, 18, 24]]
        print(f"DIFF {spec:<14}{v:<9}", " ".join(f"{d:+6.2f}(t {tt:+.1f})" for d, tt in zip(t["diff"], t["t"])))
