"""
Shared data loading and estimation helpers for the USD/IDR local-projection
study. Application code: the estimators here (Anderson-Rubin sets for LP-IV,
tidy result tables) are not part of scripts/lib.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import lib  # noqa: E402

OUT = HERE / "outputs"


def load_config() -> dict:
    return yaml.safe_load((HERE / "config.yaml").read_text(encoding="utf-8"))


def staging(cfg: dict) -> Path:
    return PROJECT_ROOT / cfg["data"]["staging"]


# ---------------------------------------------------------------- data
def bi_rate_daily(cfg: dict) -> pd.Series:
    """Daily BI policy rate (%), source glitch corrected, not spliced."""
    d = pd.read_csv(staging(cfg) / cfg["data"]["bi_rate_daily"], usecols=["TIME_PERIOD", "OBS_VALUE"])
    s = pd.Series(d["OBS_VALUE"].values, index=pd.to_datetime(d["TIME_PERIOD"])).sort_index().dropna()
    c = cfg["data"]["corrections"]["bi_rate_daily_range"]
    s.loc[c["start"]:c["end"]] = c["value"]
    return s.rename("bi_rate")


def bi_decisions(cfg: dict) -> pd.DataFrame:
    """Dates and sizes of BI rate changes (instrument switch excluded)."""
    s = bi_rate_daily(cfg)
    chg = s.diff()
    ev = chg[chg.fillna(0) != 0]
    switch = pd.Period(cfg["data"]["bi_rate_splice"]["switch_month"], "M")
    ev = ev[ev.index.to_period("M") != switch]
    return pd.DataFrame({"change": ev})


def seasonal_adjust_dlog(level100: pd.Series) -> pd.Series:
    """Remove deterministic monthly seasonality from a 100*log level via its first difference."""
    d = level100.diff()
    seasonal = d.groupby(d.index.month).transform("mean") - d.mean()
    out = level100.iloc[0] + (d - seasonal).fillna(0.0).cumsum()
    out[level100.isna()] = np.nan
    return out


def monthly(cfg: dict, start: str | None = None) -> pd.DataFrame:
    """Monthly estimation frame: transformed variables and shock series."""
    p = pd.read_csv(staging(cfg) / cfg["data"]["monthly_panel"], index_col=0, parse_dates=True)
    for m, v in cfg["data"]["corrections"]["bi_rate_monthly"].items():
        p.loc[pd.Timestamp(m + "-01"), "bi_rate"] = v
    sp = cfg["data"]["bi_rate_splice"]
    bi = p["bi_rate"].copy()
    bi[bi.index < pd.Timestamp(sp["switch_month"] + "-01")] += sp["shift_pp"]

    df = pd.DataFrame(index=p.index)
    df["idr"] = 100 * np.log(p["idr_usd_eop"])
    df["idr_avg"] = 100 * np.log(p["idr_usd"])
    df["bi_rate"] = bi
    df["bi_rate_raw"] = p["bi_rate"]
    cpi = 100 * np.log(p["cpi"])
    df["cpi"] = seasonal_adjust_dlog(cpi) if cfg["data"]["cpi_seasonal"] else cpi
    df["cpi_nsa"] = cpi
    for c in ["reserves", "us_ip", "us_cpi", "brent", "usd_broad", "ctot", "imports"]:
        df[c] = 100 * np.log(p[c])
    for c in ["us2y", "us1y", "ffr", "vix"]:
        df[c] = p[c]
    for c, months in cfg["data"]["corrections"].get("interpolate_monthly", {}).items():
        for m in months:
            t = pd.Timestamp(m + "-01")
            if not np.isnan(df.loc[t, c]):
                raise ValueError(f"{c} {m} is no longer missing: remove the interpolation")
            df.loc[t, c] = 0.5 * (df[c].shift(1).loc[t] + df[c].shift(-1).loc[t])
    df["cds"] = p["cds_5y"]
    fxi = p["fxi_proxy"] / 1000.0                     # USD bn per month
    df["fxi"] = fxi
    df["fxi_cum"] = fxi.cumsum().where(fxi.notna())    # cumulative, USD bn
    for c in p.columns:
        if c.startswith(("jk_", "bs_")):
            df[c] = p[c]
    s = start or cfg["data"]["sample_start"]
    return df.loc[s: cfg["data"]["sample_end"]]


def fx_daily(cfg: dict) -> pd.DataFrame:
    return pd.read_csv(staging(cfg) / cfg["data"]["fx_daily"], index_col=0, parse_dates=True)


def fomc_events(cfg: dict) -> pd.DataFrame:
    return pd.read_csv(staging(cfg) / cfg["data"]["fomc_events"], index_col=0, parse_dates=True)


# ---------------------------------------------------------------- results
def irf_to_long(irf, block: str, spec: str, extra: dict | None = None) -> pd.DataFrame:
    """Tidy table from an IRFContainer: one row per (shock, variable, h)."""
    rows = []
    for j, sh in enumerate(irf.shock_names):
        for i, v in enumerate(irf.variable_names):
            for h in range(irf.median.shape[0]):
                rows.append({
                    "block": block, "spec": spec, "shock": sh, "variable": v, "h": h,
                    "median": irf.median[h, i, j],
                    "lo68": irf.lower_68[h, i, j], "hi68": irf.upper_68[h, i, j],
                    "lo90": irf.lower_90[h, i, j], "hi90": irf.upper_90[h, i, j],
                    **(extra or {}),
                })
    return pd.DataFrame(rows)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=float))


# ---------------------------------------------------------------- LP-IV: AR sets
def _nw_meat(scores: np.ndarray, L: int) -> np.ndarray:
    S = scores.T @ scores
    for lag in range(1, L + 1):
        w = 1.0 - lag / (L + 1.0)
        G = scores[lag:].T @ scores[:-lag]
        S += w * (G + G.T)
    return S


def shock_history(shocks: pd.DataFrame, index: pd.DatetimeIndex, current: list[str],
                  lags: dict[str, int]) -> pd.DataFrame:
    """Shock controls for an LP: current values of ``current`` and lags 1..L.

    ``shocks`` is a monthly frame on a gap-free index that starts early
    enough for every lag (the lags are taken from the full series, not from
    the estimation sample). ``lags`` maps a column to its number of lags.
    The result is aligned to ``index`` and is passed as ``extra_controls``,
    which the lib uses at date t without further lagging.
    """
    cols = {c: shocks[c] for c in current}
    for c, L in lags.items():
        for j in range(1, L + 1):
            cols[f"{c}_l{j}"] = shocks[c].shift(j)
    out = pd.DataFrame(cols).reindex(index)
    if out.isna().to_numpy().any():
        raise ValueError("shock history has gaps on the estimation sample")
    return out


def anderson_rubin_sets(data: pd.DataFrame, instrument: np.ndarray, policy_var: str,
                        response_vars: list[str], horizon: int, lags: int,
                        levels=(0.68, 0.90), extra_controls: pd.DataFrame | None = None,
                        scale: float = 1.0) -> pd.DataFrame:
    """Weak-instrument-robust Anderson-Rubin confidence sets for LP-IV.

    For horizon h and candidate effect b, regress y_{t+h} - b x_t on the
    instrument z_t and the LP controls; b is in the set when the HAC
    (Newey-West, h+1 lags) Wald statistic on z is below the chi2(1)
    critical value. The statistic is a ratio of quadratics in b, so the
    set is solved exactly: a bounded interval when the first stage is
    significant at that level, otherwise the union of two rays or the
    whole line. Effects are per unit of ``policy_var`` times ``scale``.
    Controls are those of lib.lp_iv_irf (lags of every column of data,
    plus extra_controls).

    The first stage is re-estimated on each horizon's sample (the first
    T - h usable months), so ``iv_point`` = scale * (reduced form) / (first
    stage) is the point estimate that matches the set, with a delta-method
    standard error ``iv_se``; ``first_stage_coef``, ``first_stage_se`` and
    ``n_obs`` report that first stage by horizon. (lib.lp_iv_irf divides
    every horizon's reduced form by one full-sample first stage instead.)
    """
    from scipy.stats import chi2

    controls, valid = lib.build_lp_controls(data, lags, extra_controls=extra_controls)
    z = np.asarray(instrument).ravel()[valid]
    Y = data.values
    xi = data.columns.get_loc(policy_var)
    rows = []
    for h in range(horizon + 1):
        n = len(valid) - h
        X = np.column_stack([np.ones(n), z[:n], controls[:n]])
        Q = np.linalg.pinv(X.T @ X)
        x = Y[valid[:n], xi]
        bx = Q @ X.T @ x
        ex = x - X @ bx
        k = X.shape[1]
        corr = n / (n - k)
        for v in response_vars:
            y = Y[valid[:n] + h, data.columns.get_loc(v)]
            by = Q @ X.T @ y
            ey = y - X @ by
            sy, sx = X * ey[:, None], X * ex[:, None]
            L = h + 1
            Syy, Sxx = _nw_meat(sy, L), _nw_meat(sx, L)
            Ssum = _nw_meat(sy + sx, L)
            vyy = corr * (Q @ Syy @ Q)[1, 1]
            vxx = corr * (Q @ Sxx @ Q)[1, 1]
            vc = corr * (Q @ (Ssum - Syy - Sxx) @ Q)[1, 1]
            py, px = by[1], bx[1]
            theta = py / px
            # delta-method (Wald) variance of py/px; vc is twice Cov(py, px)
            v_theta = (vyy - theta * vc + theta ** 2 * vxx) / px ** 2
            row = {"variable": v, "h": h, "iv_point": scale * theta,
                   "iv_se": abs(scale) * np.sqrt(max(v_theta, 0.0)),
                   "first_stage_coef": px, "first_stage_se": np.sqrt(vxx),
                   "first_stage_t2": px ** 2 / vxx, "n_obs": n}
            for lev in levels:
                c = chi2.ppf(lev, 1)
                a = px ** 2 - c * vxx
                b = -(2 * py * px - c * vc)
                cc = py ** 2 - c * vyy
                disc = b * b - 4 * a * cc
                tag = f"{int(round(lev * 100))}"
                if a > 0 and disc >= 0:
                    r1, r2 = sorted([(-b - np.sqrt(disc)) / (2 * a), (-b + np.sqrt(disc)) / (2 * a)])
                    lo, hi, kind = scale * r1, scale * r2, "bounded"
                elif a < 0 and disc > 0:
                    r1, r2 = sorted([(-b - np.sqrt(disc)) / (2 * a), (-b + np.sqrt(disc)) / (2 * a)])
                    lo, hi, kind = scale * r1, scale * r2, "two_rays"   # (-inf, lo] U [hi, inf)
                elif a < 0:
                    lo, hi, kind = -np.inf, np.inf, "whole_line"
                else:
                    lo, hi, kind = np.nan, np.nan, "empty"
                if scale < 0 and kind in ("bounded", "two_rays"):
                    lo, hi = hi, lo
                row.update({f"ar{tag}_lo": lo, f"ar{tag}_hi": hi, f"ar{tag}_kind": kind})
            rows.append(row)
    return pd.DataFrame(rows)
