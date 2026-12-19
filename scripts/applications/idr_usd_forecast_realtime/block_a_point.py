"""Block A: daily point forecasts on both clocks, scored against the random walk.

For every origin on the ECB clock (2004-2026) and the JISDOR clock (2013-2026)
the script computes the benchmarks and the mechanism forecasts of
s_{t+h} - s_t (common.point_forecasts), then scores them from the
pre-registered first origin: MAE and RMSE relative to the random walk,
Diebold-Mariano (one-sided p, Holm-adjusted across challengers), Clark-West,
Giacomini-White with stress and trend instruments, subperiods and regimes, and
the model confidence set.

Outputs (outputs/): a_forecasts_<clock>.csv.gz, a_eval.csv, a_eval_split.csv,
a_mcs.csv, a_diag.json.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

MODELS = ["rw", "drift", "ar1", "local_level", "uip", "ppp_pull", "momentum", "carry_reg",
          "ppp_reg", "global_ridge", "policy_reg", "fed_reg", "combination"]
START_INDEX = 250          # forecasts are computed from here (history for density errors)


def forecast_table(clock: str) -> pd.DataFrame:
    P = C.build_panel(clock)
    D = C.Data(P)
    ll = C.LocalLevel()
    rows = []
    for t in range(START_INDEX, D.n):
        fc, fb = C.point_forecasts(D, t, ll)
        for h in C.H:
            act = D.s[t + h] - D.s[t] if t + h < D.n else np.nan
            for m in MODELS:
                flag = fb.get(m, False)
                rows.append((t, D.dates[t], h, m, fc[m][h], act,
                             flag[h] if isinstance(flag, dict) else flag))
    F = pd.DataFrame(rows, columns=["t", "date", "h", "model", "f", "actual", "fallback"])
    F["stress"] = P["stress"].to_numpy()[F["t"]]
    F["trend"] = P["trend"].to_numpy()[F["t"]]
    return F


def lookahead_check(clock: str, origins=(0.3, 0.5, 0.7, 0.9)) -> dict:
    """Forecasts at an origin must not change when later rows are removed."""
    P = C.build_panel(clock)
    out = {}
    for q in origins:
        t = int(q * len(P))
        # Refit the Fed transformation from the raw prefix. Truncating an
        # already-transformed panel cannot detect a full-sample rotation.
        prefix = C.build_panel(clock, through=P.index[t])
        pd.testing.assert_frame_equal(prefix, P.iloc[:t + 1], check_freq=False)
        def at_origin(panel):
            data, ll = C.Data(panel), C.LocalLevel()
            for j in range(START_INDEX, t, ll.m["reestimate_every"]):
                ll(data, j)
            return C.point_forecasts(data, t, ll)[0]
        full, cut = at_origin(P), at_origin(prefix)
        dmax = max(abs(full[m][h] - cut[m][h]) for m in MODELS for h in C.H)
        if not np.isfinite(dmax) or dmax > 1e-12:
            raise AssertionError(f"forecast changed at {P.index[t]}: {dmax}")
        out[str(P.index[t].date())] = dmax
    return out


def score(F: pd.DataFrame, clock: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ev = C.cfg()["evaluation"]
    first = pd.Timestamp(ev["first_origin"][clock])
    E = F[(F["date"] >= first) & F["actual"].notna()].copy()
    E["e"] = E["actual"] - E["f"]
    res, split, mcs_rows = [], [], []
    for h in C.H:
        Eh = E[E["h"] == h]
        W = Eh.pivot(index="t", columns="model", values="e")[MODELS]
        Fh = Eh.pivot(index="t", columns="model", values="f")[MODELS]
        Z = Eh[Eh["model"] == "rw"].set_index("t")[["stress", "trend"]].loc[W.index]
        aw = W.abs()
        rw = aw["rw"].to_numpy()
        p_one = {}
        for m in MODELS:
            a = aw[m].to_numpy()
            dm = C.dm_test(a, rw, h) if m != "rw" else dict(stat=np.nan, p=np.nan, p_one=np.nan)
            cw = C.clark_west(W["rw"], W[m], Fh[m], h) if m != "rw" else dict(p_one=np.nan)
            zz = np.c_[np.ones(len(Z)), Z.to_numpy()]
            gw = C.giacomini_white(a, rw, zz, h) if m != "rw" else dict(p=np.nan)
            p_one[m] = dm["p_one"]
            res.append(dict(clock=clock, h=h, model=m, n=len(a), mae=100 * a.mean(),
                            rmse=100 * np.sqrt((W[m] ** 2).mean()), bias=-100 * W[m].mean(),
                            rel_mae=a.mean() / rw.mean(),
                            rel_rmse=np.sqrt((W[m] ** 2).mean() / (W["rw"] ** 2).mean()),
                            dm_stat=dm["stat"], dm_p=dm["p"], dm_p_one=dm["p_one"],
                            cw_p_one=cw["p_one"], gw_p=gw["p"],
                            fallback_share=float(Eh[Eh["model"] == m]["fallback"].mean())))
        adj = C.holm({m: v for m, v in p_one.items() if m != "rw"})
        for r in res:
            if r["clock"] == clock and r["h"] == h:
                r["dm_p_one_holm"] = adj.get(r["model"], np.nan)
        # subperiods (by origin date) and regimes
        dates = Eh[Eh["model"] == "rw"].set_index("t")["date"].loc[W.index]
        groups = {f"period:{k}": (dates >= v[0]) & (dates <= v[1]) for k, v in ev["periods"].items()}
        groups.update({"regime:stress": Z["stress"] == 1, "regime:calm": Z["stress"] == 0,
                       "regime:trend": Z["trend"] == 1, "regime:no_trend": Z["trend"] == 0})
        for g, mask in groups.items():
            mask = mask.to_numpy()
            if mask.sum() < 30:
                continue
            for m in MODELS:
                a = aw[m].to_numpy()[mask]
                b = rw[mask]
                dm = C.dm_test(a, b, h) if m != "rw" else dict(p_one=np.nan, p=np.nan)
                split.append(dict(clock=clock, h=h, group=g, model=m, n=int(mask.sum()),
                                  mae=100 * a.mean(), rel_mae=a.mean() / b.mean(),
                                  bias=-100 * W[m].to_numpy()[mask].mean(), dm_p=dm["p"],
                                  dm_p_one=dm["p_one"]))
        mc = C.mcs({m: aw[m].to_numpy() for m in MODELS}, h, ev["mcs"]["alpha"],
                   ev["mcs"]["bootstrap"], C.cfg()["run"]["random_seed"] + h)
        for m, p in mc.items():
            mcs_rows.append(dict(clock=clock, h=h, model=m, mcs_p=p, in_mcs=p >= ev["mcs"]["alpha"]))
    return pd.DataFrame(res), pd.DataFrame(split), pd.DataFrame(mcs_rows)


def no_fed_sensitivity(F, results, clock):
    """Replace only the combination in a separate 12-challenger family."""
    members = [m for m in C.cfg()["models"]["combination"]["members"] if m != "fed_reg"]
    first = pd.Timestamp(C.cfg()["evaluation"]["first_origin"][clock])
    sample = F.loc[(F.date >= first) & F.actual.notna()]
    rows = []
    for h, group in sample.groupby("h"):
        forecasts = group.pivot(index="t", columns="model", values="f")
        y = group[group.model == "rw"].set_index("t").actual.loc[forecasts.index]
        errors = (y - forecasts[members].mean(axis=1, skipna=False)).abs()
        if errors.isna().any():
            raise ValueError("incomplete no-Fed comparison")
        dm = C.dm_test(errors, y.abs(), h)
        family = results[(results.h == h) & (results.model != "rw")].set_index("model").dm_p_one.to_dict()
        family["combination"] = dm["p_one"]
        rows.append(dict(clock=clock, h=h, model="combination_no_fed", n=len(y),
                         rel_mae=errors.mean() / y.abs().mean(), dm_p_one=dm["p_one"],
                         dm_p_one_holm=C.holm(family)["combination"]))
    return pd.DataFrame(rows)


def run(clocks=("ecb", "jisdor")) -> dict:
    C.OUT.mkdir(parents=True, exist_ok=True)
    diag = {}
    allres, allsplit, allmcs, sensitivity = [], [], [], []
    for clock in clocks:
        t0 = time.time()
        F = forecast_table(clock)
        F.to_csv(C.OUT / f"a_forecasts_{clock}.csv.gz", index=False)
        r, s, m = score(F, clock)
        sensitivity.append(no_fed_sensitivity(F, r, clock))
        allres.append(r); allsplit.append(s); allmcs.append(m)
        first = pd.Timestamp(C.cfg()["evaluation"]["first_origin"][clock])
        diag[clock] = {"n_origins_scored_h1": int(r.query("h == 1 and model == 'rw'")["n"].iloc[0]),
                       "first_origin": str(first.date()),
                       "last_origin": str(F["date"].max().date()),
                       "lookahead_max_abs_diff": lookahead_check(clock),
                       "seconds": round(time.time() - t0, 1)}
        print(f"  {clock}: {len(F):,d} forecast rows in {diag[clock]['seconds']} s")
    pd.concat(sensitivity).to_csv(C.OUT / "a_no_fed.csv", index=False)
    pd.concat(allres).to_csv(C.OUT / "a_eval.csv", index=False)
    pd.concat(allsplit).to_csv(C.OUT / "a_eval_split.csv", index=False)
    pd.concat(allmcs).to_csv(C.OUT / "a_mcs.csv", index=False)
    (C.OUT / "a_diag.json").write_text(json.dumps(diag, indent=1))
    return diag


if __name__ == "__main__":
    print(json.dumps(run(), indent=1))
