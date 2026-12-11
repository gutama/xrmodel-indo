"""
Block A: US monetary-policy and central-bank-information shocks
(Jarocinski-Karadi 2020, updated to 2026) and the rupiah.

  * Headline: lag-augmented LP of each outcome on the JK policy shock, with
    the information shock in the same regression (and vice versa), per one
    standard deviation of the monthly shock.
  * Second layer: LP-IV of the same outcomes on the US 2-year yield
    instrumented by the JK policy shock, per +25 bp, with weak-instrument-
    robust Anderson-Rubin sets (common.anderson_rubin_sets).
  * Robustness: 12 lags; Newey-West LP without lag augmentation;
    Bauer-Swanson (2023) orthogonalised surprises (to 2023-12); Bayesian LP.

Writes outputs/a_fed_lp.csv (tidy IRFs), outputs/a_fed_ar.csv (AR sets),
outputs/a_fed_diag.json.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

import common as C  # noqa: E402
from common import lib  # noqa: E402


def _lp(data, shock, other, horizon, lags, aug, label, ci, spec, responses):
    irf = lib.lp_irf(
        data, shock.loc[data.index].values, horizon=horizon, lags=lags,
        response_vars=responses, shock_name=label,
        extra_controls=None if other is None else other.loc[data.index].to_frame(),
        lag_augmented=aug, credible_intervals=ci,
    )
    return C.irf_to_long(irf, "A", spec, {"n_obs": irf.metadata["n_obs_effective"], "lags": lags})


def run(cfg: dict) -> dict:
    a, lp = cfg["block_a"], cfg["lp"]
    H, p, ci = lp["horizon"], lp["lags"], tuple(lp["credible_intervals"])
    df = C.monthly(cfg)
    ctrl, outs, add_one = lp["controls"], lp["outcomes"], lp["add_one_outcomes"]

    sd = {k: float(df[a[k]].std()) for k in ("shock", "info_shock")}
    mp = (df[a["shock"]] / sd["shock"]).rename("mp")
    cbi = (df[a["info_shock"]] / sd["info_shock"]).rename("cbi")
    base = df[ctrl].dropna()

    tabs = []
    for shock, other, label in [(mp, cbi, "mp"), (cbi, mp, "cbi")]:
        tabs.append(_lp(base, shock, other, H, p, lp["lag_augmented"], label, ci, "baseline", outs))
        for extra in add_one:
            data = df[ctrl + [extra]].dropna()
            tabs.append(_lp(data, shock, other, H, p, lp["lag_augmented"], label, ci, "baseline", [extra]))
        tabs.append(_lp(base, shock, other, H, lp["lags_robust"], lp["lag_augmented"], label, ci, "lags12", outs))
        tabs.append(_lp(base, shock, other, H, p, False, label, ci, "nw_no_augmentation", outs))

    # Bauer-Swanson orthogonalised surprises (single shock, ends 2023-12)
    bs_name = a["robustness"]["bauer_swanson"]
    bs_df = df.loc[: "2023-12"]
    bs = (bs_df[bs_name] / bs_df[bs_name].std()).rename("bs")
    bs_base = bs_df[ctrl].dropna()
    tabs.append(_lp(bs_base, bs, None, H, p, lp["lag_augmented"], "bs_mps_orth", ci, "bauer_swanson", outs))
    # JK on the same 2006-2023 window, for a like-for-like comparison
    tabs.append(_lp(bs_base, mp, cbi, H, p, lp["lag_augmented"], "mp", ci, "jk_to_2023", outs))

    # Bayesian LP (experimental in lib): shrink toward the iterated VAR
    blp = lib.blp_irf(base, mp.loc[base.index].values, horizon=H, lags=p,
                      shrinkage=a["robustness"]["blp_shrinkage"], response_vars=outs,
                      shock_name="mp", extra_controls=cbi.loc[base.index].to_frame(),
                      credible_intervals=ci)
    tabs.append(C.irf_to_long(blp, "A", "bayesian_lp", {"n_obs": len(base) - p, "lags": p}))

    # LP-IV: US 2y instrumented by the JK policy shock, per +25 bp
    iv = a["lp_iv"]
    scale = iv["scale_bp"] / 100.0
    iv_tabs, ar_tabs, first_stage = [], [], {}
    for spec, data, resp in [("lp_iv", base, outs)] + [
            ("lp_iv", df[ctrl + [e]].dropna(), [e]) for e in add_one]:
        irf, fs = lib.lp_iv_irf(data, mp.loc[data.index].values, iv["policy_var"], horizon=H, lags=p,
                                response_vars=resp, shock_name="us2y_iv_jk_mp",
                                hac_lag_rule=iv["hac_lag_rule"],
                                extra_controls=cbi.loc[data.index].to_frame(), credible_intervals=ci)
        t = C.irf_to_long(irf, "A", spec, {"n_obs": fs["n_obs"], "lags": p})
        for c in ["median", "lo68", "hi68", "lo90", "hi90"]:
            t[c] *= scale
        iv_tabs.append(t)
        first_stage[",".join(resp)] = fs
        ar = C.anderson_rubin_sets(data, mp.loc[data.index].values, iv["policy_var"], resp, H, p,
                                   levels=tuple(iv["ar_levels"]),
                                   extra_controls=cbi.loc[data.index].to_frame(), scale=scale)
        ar_tabs.append(ar)

    long = pd.concat(tabs + iv_tabs, ignore_index=True)
    ar = pd.concat(ar_tabs, ignore_index=True)
    C.OUT.mkdir(parents=True, exist_ok=True)
    long.to_csv(C.OUT / "a_fed_lp.csv", index=False)
    ar.to_csv(C.OUT / "a_fed_ar.csv", index=False)

    sd_bp = {k: 100 * v for k, v in sd.items()}
    diag = {
        "sample": [str(base.index[0].date()), str(base.index[-1].date())],
        "n_months": len(base),
        "shock_sd_bp": sd_bp,
        "bs_sd_bp": 100 * float(bs_df[bs_name].std()),
        "first_stage": first_stage,
        "corr_mp_cbi": float(np.corrcoef(df[a["shock"]], df[a["info_shock"]])[0, 1]),
    }
    C.write_json(C.OUT / "a_fed_diag.json", diag)
    return diag


if __name__ == "__main__":
    import json
    print(json.dumps(run(C.load_config()), indent=1, default=float))
