"""
Block E: did Bank Indonesia's domestic non-deliverable forwards (DNDF,
launched 1 Nov 2018) lower rupiah volatility?

Outcome: monthly realised volatility of daily USD exchange rates, annualised
%, from weekday log changes (sqrt(252 * mean squared change)).

Synthetic control (Abadie, Diamond & Hainmueller 2010): non-negative donor
weights summing to one that minimise the pre-period squared gap in the
outcome itself (no covariates). Inference: placebos in space (each donor
treated in turn with the remaining donors; rank of the post/pre RMSPE
ratio) and a placebo in time (fake treatment 2016-11, same window lengths).
Cross-check: difference-in-differences event study, rupiah vs the donor
average, with currency and month fixed effects.

Robustness (Stage 5): log volatility as the outcome; the first-run post
window to Feb 2020 as a comparison. Review revision: the post-period
statistics without November 2018, the launch month, when BI also raised its
policy rate (weights still fit on the same pre-period).

Writes outputs/e_vol_monthly.csv, outputs/e_sc_path*.csv,
outputs/e_sc_placebos*.csv, outputs/e_did.csv and outputs/e_dndf_diag.json.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

import common as C  # noqa: E402


def realised_vol(fx: pd.DataFrame) -> pd.DataFrame:
    wk = fx[fx.index.dayofweek < 5]
    out = {}
    for c in wk.columns:
        s = wk[c].dropna()
        r = 100 * np.log(s).diff().dropna()
        g = r.groupby(r.index.to_period("M"))
        v = np.sqrt(252 * g.apply(lambda x: np.mean(x ** 2)))
        v[g.count() < 10] = np.nan
        out[c] = v
    vol = pd.DataFrame(out)
    vol.index = vol.index.to_timestamp()
    return vol


def sc_weights(y1: np.ndarray, Y0: np.ndarray) -> np.ndarray:
    J = Y0.shape[1]

    def loss(w):
        e = y1 - Y0 @ w
        return e @ e

    def grad(w):
        return -2 * Y0.T @ (y1 - Y0 @ w)

    res = minimize(loss, np.full(J, 1.0 / J), jac=grad, method="SLSQP",
                   bounds=[(0.0, 1.0)] * J,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0}],
                   options={"maxiter": 1000, "ftol": 1e-12})
    w = np.clip(res.x, 0, None)
    return w / w.sum()


def synth(vol: pd.DataFrame, treated: str, donors: list[str], pre, post, skip=()) -> dict:
    """Weights fit on ``pre``; post-period statistics exclude the months in ``skip``."""
    pre_df = vol.loc[pre[0]:pre[1]]
    post_df = vol.loc[post[0]:post[1]]
    post_df = post_df[~post_df.index.strftime("%Y-%m").isin(list(skip))]
    w = sc_weights(pre_df[treated].values, pre_df[donors].values)
    full = vol.loc[pre[0]:post[1]]
    synth_path = full[donors].values @ w
    gap = full[treated].values - synth_path
    n_pre = len(pre_df)
    post_mask = ~full.index[n_pre:].strftime("%Y-%m").isin(list(skip))
    gpost = gap[n_pre:][post_mask]
    rmspe_pre = float(np.sqrt(np.mean(gap[:n_pre] ** 2)))
    rmspe_post = float(np.sqrt(np.mean(gpost ** 2)))
    return {
        "weights": dict(zip(donors, w)),
        "path": pd.DataFrame({"actual": full[treated].values, "synthetic": synth_path, "gap": gap},
                             index=full.index),
        "rmspe_pre": rmspe_pre, "rmspe_post": rmspe_post,
        "ratio": rmspe_post / rmspe_pre,
        "mean_gap_post": float(np.mean(gpost)),
        "mean_actual_post": float(post_df[treated].mean()),
        "mean_gap_pre": float(np.mean(gap[:n_pre])),
    }


def placebo_window(pre, post, fake: str) -> tuple[list[str], list[str]]:
    n_post = len(pd.period_range(post[0], post[1], freq="M"))
    f = pd.Period(fake, "M")
    return [pre[0], str(f - 1)], [str(f), str(f + n_post - 1)]


def analyse(panel: pd.DataFrame, e: dict, pre, post, did_window, skip=()) -> tuple[dict, dict]:
    """Synthetic control, placebos and DiD for one outcome panel and window.

    ``skip`` lists post-period months ("YYYY-MM") left out of every post
    statistic (and of the DiD sample).
    """
    units = [e["treated"]] + e["donors"]
    sub = panel.loc[pre[0]:post[1]]
    if sub.isna().any().any():
        raise ValueError(f"missing realised volatility in window: {sub.isna().sum()[lambda x: x > 0].to_dict()}")

    main = synth(panel, e["treated"], e["donors"], pre, post, skip)

    # placebos in space: each donor treated, the other donors as its pool
    plac = [{"unit": e["treated"], "ratio": main["ratio"], "mean_gap_post": main["mean_gap_post"],
             "rmspe_pre": main["rmspe_pre"], "rmspe_post": main["rmspe_post"]}]
    paths = {e["treated"]: main["path"]["gap"]}
    for d in e["donors"]:
        pool = [x for x in e["donors"] if x != d]
        r = synth(panel, d, pool, pre, post, skip)
        plac.append({"unit": d, "ratio": r["ratio"], "mean_gap_post": r["mean_gap_post"],
                     "rmspe_pre": r["rmspe_pre"], "rmspe_post": r["rmspe_post"]})
        paths[d] = r["path"]["gap"]
    plac = pd.DataFrame(plac)
    n_units = len(plac)
    rank_ratio = int((plac["ratio"] >= main["ratio"]).sum())
    rank_neg_gap = int((plac["mean_gap_post"] <= main["mean_gap_post"]).sum())

    # placebo in time
    pre_t, post_t = placebo_window(pre, post, e["placebo_in_time"])
    fake = synth(panel, e["treated"], e["donors"], pre_t, post_t)

    # DiD event study: rupiah vs donors, currency and month FE (window around treatment)
    T0 = pd.Period(e["treatment_month"], "M")
    k0, k1 = did_window
    win = panel.loc[str(T0 + k0): str(T0 + k1)].copy()
    win = win[~win.index.strftime("%Y-%m").isin(list(skip))]
    long = win.stack().rename("vol").reset_index()
    long.columns = ["month", "ccy", "vol"]
    long["k"] = (long["month"].dt.to_period("M") - T0).apply(lambda x: x.n)
    long["treated"] = (long.ccy == e["treated"]).astype(float)
    X = pd.get_dummies(long[["ccy"]].astype(str), drop_first=True, dtype=float)
    X = X.join(pd.get_dummies(long["month"].astype(str), prefix="m", drop_first=True, dtype=float))
    ks = [k for k in range(k0, k1 + 1) if k != -1]
    for k in ks:
        X[f"ev_{k}"] = ((long.k == k) & (long.treated == 1)).astype(float)
    res = sm.OLS(long["vol"], sm.add_constant(X)).fit(cov_type="HC1")
    did = pd.DataFrame({"k": ks, "coef": [res.params[f"ev_{k}"] for k in ks],
                        "se_hc1": [res.bse[f"ev_{k}"] for k in ks]})
    # static DiD: post (k>=0) vs pre (k<0)
    long["post_treat"] = ((long.k >= 0) & (long.treated == 1)).astype(float)
    Xs = pd.get_dummies(long[["ccy"]].astype(str), drop_first=True, dtype=float)
    Xs = Xs.join(pd.get_dummies(long["month"].astype(str), prefix="m", drop_first=True, dtype=float))
    Xs["post_treat"] = long["post_treat"]
    rs = sm.OLS(long["vol"], sm.add_constant(Xs)).fit(cov_type="HC1")
    # permutation for the static DiD: each donor as the "treated" unit
    perm = []
    for u in units:
        lt = long.copy()
        lt["pt"] = ((lt.k >= 0) & (lt.ccy == u)).astype(float)
        Xp = Xs.drop(columns="post_treat").assign(pt=lt["pt"])
        perm.append({"unit": u, "coef": sm.OLS(lt["vol"], sm.add_constant(Xp)).fit().params["pt"]})
    perm = pd.DataFrame(perm)
    did_static = float(rs.params["post_treat"])
    perm_rank = int((perm["coef"] <= did_static).sum())

    diag = {
        "pre": list(pre), "post": list(post), "skip": list(skip),
        "weights": {k: round(v, 4) for k, v in main["weights"].items() if v > 1e-4},
        "rmspe_pre": main["rmspe_pre"], "rmspe_post": main["rmspe_post"], "ratio": main["ratio"],
        "mean_gap_post": main["mean_gap_post"], "mean_gap_pre": main["mean_gap_pre"],
        "mean_actual_post": main["mean_actual_post"],
        "mean_actual_pre": float(panel.loc[pre[0]:pre[1], e["treated"]].mean()),
        "pre_months": int(len(panel.loc[pre[0]:pre[1]])),
        "post_months": int(len(panel.loc[post[0]:post[1]])) - len(skip),
        "placebo_space": {"n_units": n_units, "rank_ratio_desc": rank_ratio,
                          "p_ratio": rank_ratio / n_units,
                          "rank_mean_gap_asc": rank_neg_gap, "p_mean_gap_one_sided": rank_neg_gap / n_units},
        "placebo_time": {"pre": pre_t, "post": post_t, "mean_gap_post": fake["mean_gap_post"],
                         "ratio": fake["ratio"], "rmspe_pre": fake["rmspe_pre"]},
        "did_static": {"coef": did_static, "se_hc1": float(rs.bse["post_treat"]),
                       "perm_rank_asc": perm_rank, "perm_p_one_sided": perm_rank / len(perm),
                       "window": [str(T0 + k0), str(T0 + k1)]},
    }
    arts = {"path": main["path"], "placebo_gaps": pd.DataFrame(paths), "placebos": plac,
            "did": did, "path_placebo_time": fake["path"]}
    return diag, arts


def run(cfg: dict) -> dict:
    e = cfg["block_e"]
    fx = C.fx_daily(cfg)
    vol = realised_vol(fx)
    units = [e["treated"]] + e["donors"]
    panel = vol[units]
    T0 = pd.Period(e["treatment_month"], "M")

    diag, arts = analyse(panel, e, e["pre"], e["post"], e["did_event_window"])
    # robustness: log volatility, same windows
    diag_log, arts_log = analyse(np.log(panel), e, e["pre"], e["post"], e["did_event_window"])
    # comparison: first-run post window (to 2020-02)
    k1_first = (pd.Period(e["post_first_run"][1], "M") - T0).n
    diag_first, _ = analyse(panel, e, e["pre"], e["post_first_run"],
                            [e["did_event_window"][0], k1_first])
    # review revision: leave out the launch month (BI also hiked in Nov 2018)
    diag_skip, _ = analyse(panel, e, e["pre"], e["post"], e["did_event_window"],
                           skip=(e["treatment_month"],))
    nov = arts["path"].loc[e["treatment_month"] + "-01"]
    diag["launch_month"] = {"actual": float(nov["actual"]), "synthetic": float(nov["synthetic"]),
                            "gap": float(nov["gap"])}
    diag["robustness"] = {"log_vol": diag_log, "post_to_2020m02": diag_first,
                          "excl_launch_month": diag_skip}

    C.OUT.mkdir(parents=True, exist_ok=True)
    vol.to_csv(C.OUT / "e_vol_monthly.csv")
    arts["path"].to_csv(C.OUT / "e_sc_path.csv")
    arts_log["path"].to_csv(C.OUT / "e_sc_path_log.csv")
    arts["placebo_gaps"].to_csv(C.OUT / "e_sc_placebo_gaps.csv")
    arts["placebos"].to_csv(C.OUT / "e_sc_placebos.csv", index=False)
    arts_log["placebos"].to_csv(C.OUT / "e_sc_placebos_log.csv", index=False)
    arts["did"].to_csv(C.OUT / "e_did.csv", index=False)
    arts["path_placebo_time"].to_csv(C.OUT / "e_sc_path_placebo_time.csv")
    C.write_json(C.OUT / "e_dndf_diag.json", diag)
    return diag


if __name__ == "__main__":
    import json
    print(json.dumps(run(C.load_config()), indent=1, default=float))
    print(pd.read_csv(C.OUT / "e_sc_placebos.csv").sort_values("ratio", ascending=False).round(3).to_string())
