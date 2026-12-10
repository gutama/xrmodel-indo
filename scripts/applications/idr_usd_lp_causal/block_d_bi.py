"""
Block D: Bank Indonesia policy-rate shocks from a Romer-Romer-style rule.

Step 1: regress the month-end change in the (spliced) BI rate on information
available before the BI decision: lagged inflation and its momentum, the
lagged policy rate and its changes, last month's rupiah change, the rupiah's
change from month-end to the day before the decision (daily data), US rates,
VIX, terms of trade, reserves and an activity proxy (imports growth). The
residual is the BI policy shock.

Step 2: lag-augmented LP of the same outcomes as block A on the shock, per
+25 bp.

The baseline rule also includes same-month changes in the US 2-year yield,
VIX, broad dollar and terms of trade (Indonesia cannot move them) and a
dummy for the months of large administered fuel-price increases. Both were
added at Stage 5 after the first rule (variant rule_v1) showed a price
puzzle and predicted US yields.

Variants (rule information set):
  baseline     as above
  rule_v1      first-run rule: no same-month global variables, no fuel dummy
  lagged_only  baseline without the pre-meeting window
  full_month   baseline with the full-month rupiah change in month t (over-controls:
               removes every within-month co-movement; a conservative bound)

Writes outputs/d_bi_rule.csv (rule coefficients), outputs/d_bi_shocks.csv,
outputs/d_bi_lp.csv and outputs/d_bi_diag.json.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402

import common as C  # noqa: E402
from common import lib  # noqa: E402


def meeting_days(cfg: dict, months: pd.DatetimeIndex) -> pd.Series:
    """Decision day of month: actual date in change months, else the year's median decision day."""
    dec = C.bi_decisions(cfg)
    first = dec.groupby(dec.index.to_period("M")).apply(lambda x: x.index.min().day)
    by_year = dec.groupby(dec.index.year).apply(lambda x: float(np.median(x.index.day)))
    out = {}
    for m in months:
        per = m.to_period("M")
        if per in first.index:
            out[m] = int(first[per])
            continue
        y = m.year
        if y in by_year.index:
            out[m] = int(round(by_year[y]))
        else:   # no decision that year: median over +/- 2 years
            near = dec[(dec.index.year >= y - 2) & (dec.index.year <= y + 2)]
            out[m] = int(round(np.median(near.index.day)))
    return pd.Series(out)


def premeeting_change(cfg: dict, months: pd.DatetimeIndex) -> pd.Series:
    """100*dlog IDR from the last fixing of month t-1 to the last fixing before the decision day."""
    idr = C.fx_daily(cfg)["IDR"].dropna()
    days = meeting_days(cfg, months)
    out = {}
    for m in months:
        prev_end = m - pd.Timedelta(days=1)
        cutoff = m + pd.Timedelta(days=int(days[m]) - 2)      # day before the decision
        p0 = idr[:prev_end]
        p1 = idr[:cutoff]
        if len(p0) == 0:
            out[m] = np.nan
        elif cutoff < m or p1.index[-1] <= p0.index[-1]:
            out[m] = 0.0                                       # no trading day before the decision
        else:
            out[m] = 100 * (np.log(p1.iloc[-1]) - np.log(p0.iloc[-1]))
    return pd.Series(out), days


def rule_frame(cfg: dict) -> pd.DataFrame:
    df = C.monthly(cfg, start="2004-01")
    f = pd.DataFrame(index=df.index)
    f["d_bi_rate"] = df["bi_rate"].diff()
    infl = df["cpi_nsa"].diff(12)
    f["infl_yoy_l1"] = infl.shift(1)
    f["d3_infl_yoy_l1"] = infl.diff(3).shift(1)
    f["bi_rate_l1"] = df["bi_rate"].shift(1)
    for k in (1, 2, 3):
        f[f"d_bi_rate_l{k}"] = f["d_bi_rate"].shift(k)
    f["d_idr_l1"] = df["idr"].diff().shift(1)
    f["d_idr_premeeting"], days = premeeting_change(cfg, df.index)
    f["meeting_day"] = days
    f["d_idr_full_month"] = df["idr"].diff()
    f["d_ffr_l1"] = df["ffr"].diff().shift(1)
    f["d_us2y_l1"] = df["us2y"].diff().shift(1)
    f["vix_l1"] = df["vix"].shift(1)
    f["d_vix_l1"] = df["vix"].diff().shift(1)
    f["d_ctot_l1"] = df["ctot"].diff().shift(1)
    f["d_reserves_l1"] = df["reserves"].diff().shift(1)
    f["d_imports_yoy_l1"] = df["imports"].diff(12).shift(1)
    # same-month global variables (Indonesia cannot move them)
    f["d_us2y"] = df["us2y"].diff()
    f["d_vix"] = df["vix"].diff()
    f["d_usd_broad"] = df["usd_broad"].diff()
    f["d_ctot"] = df["ctot"].diff()
    months = [pd.Timestamp(m + "-01") for m in cfg["block_d"]["fuel_price_hike_months"]]
    f["fuel_hike"] = f.index.isin(months).astype(float)
    return f.loc[cfg["data"]["sample_start"]: cfg["data"]["sample_end"]]


def estimate_rule(f: pd.DataFrame, regs: list[str]):
    d = f[["d_bi_rate"] + regs].dropna()
    res = sm.OLS(d["d_bi_rate"], sm.add_constant(d[regs])).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
    shock = (d["d_bi_rate"] - res.fittedvalues).rename("bi_shock")
    return res, shock


def run(cfg: dict) -> dict:
    dcfg, lp = cfg["block_d"], cfg["lp"]
    H, p, ci = lp["horizon"], lp["lags"], tuple(lp["credible_intervals"])
    scale = dcfg["normalisation_bp"] / 100.0
    f = rule_frame(cfg)
    v1_regs = list(dcfg["rule_regressors"])
    base_regs = v1_regs + list(dcfg["rule_contemporaneous_global"]) + ["fuel_hike"]
    variants = {
        "baseline": base_regs,
        "rule_v1": v1_regs,
        "lagged_only": [r for r in base_regs if r != "d_idr_premeeting"],
        "full_month": [r for r in base_regs if r != "d_idr_premeeting"] + ["d_idr_full_month"],
    }
    df = C.monthly(cfg)
    ctrl, outs = lp["controls"], lp["outcomes"]
    rule_rows, shocks, tabs, diag = [], {}, [], {}
    for name, regs in variants.items():
        res, shock = estimate_rule(f, regs)
        shocks[name] = shock
        for k in res.params.index:
            rule_rows.append({"variant": name, "term": k, "coef": res.params[k], "se": res.bse[k],
                              "t": res.tvalues[k]})
        diag[name] = {"r2": float(res.rsquared), "n": int(res.nobs),
                      "shock_sd_bp": 100 * float(shock.std()),
                      "share_months_nonzero_change": float((f["d_bi_rate"] != 0).mean())}
        base = df[ctrl].join(shock, how="inner").dropna()
        s = base.pop("bi_shock")
        specs = [("baseline" if name == "baseline" else name, base, outs, p)]
        if name == "baseline":
            specs.append(("lags12", base, outs, lp["lags_robust"]))
            for extra in lp["add_one_outcomes"]:
                d2 = df[ctrl + [extra]].join(shock, how="inner").dropna()
                specs.append(("baseline", d2.drop(columns="bi_shock"), [extra], p))
        for spec, data, resp, lags in specs:
            shock_al = shock.reindex(data.index)
            irf = lib.lp_irf(data, shock_al.values, horizon=H, lags=lags, response_vars=resp,
                             shock_name="bi_shock", lag_augmented=lp["lag_augmented"],
                             credible_intervals=ci)
            t = C.irf_to_long(irf, "D", spec, {"n_obs": irf.metadata["n_obs_effective"], "lags": lags})
            for c in ["median", "lo68", "hi68", "lo90", "hi90"]:
                t[c] *= scale
            tabs.append(t)

    C.OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rule_rows).to_csv(C.OUT / "d_bi_rule.csv", index=False)
    sh = pd.DataFrame(shocks)
    sh["d_bi_rate"] = f["d_bi_rate"]
    sh["meeting_day"] = f["meeting_day"]
    sh["d_idr_premeeting"] = f["d_idr_premeeting"]
    sh.to_csv(C.OUT / "d_bi_shocks.csv")
    pd.concat(tabs, ignore_index=True).to_csv(C.OUT / "d_bi_lp.csv", index=False)
    diag["corr_shock_variants"] = sh[list(variants)].corr().round(3).to_dict()
    C.write_json(C.OUT / "d_bi_diag.json", diag)
    return diag


if __name__ == "__main__":
    import json
    cfg = C.load_config()
    print(json.dumps(run(cfg), indent=1, default=float))
    R = pd.read_csv(C.OUT / "d_bi_rule.csv")
    print(R[R.variant == "baseline"].round(3).to_string())
    L = pd.read_csv(C.OUT / "d_bi_lp.csv")
    for (spec, v), t in L.groupby(["spec", "variable"], sort=False):
        t = t.set_index("h").loc[[0, 1, 3, 6, 12, 18, 24]]
        print(f"{spec:<12}{v:<9}", " ".join(f"{m:+6.2f}[{a:+.2f},{b:+.2f}]" for m, a, b in zip(t["median"], t.lo90, t.hi90)))
