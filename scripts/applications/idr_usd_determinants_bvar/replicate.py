"""
USD/IDR determinants and policy levers: quarterly small-open-economy BVAR.

Mode C application (MaRCo@BIS). Thin orchestration over ``scripts/lib``:

  1. build the model variables from the ``idr_quarterly`` cache (fetch_data.py)
  2. Minnesota BVAR with the foreign block exogenous (``exogenous_block``)
  3. diagnostics (residuals, stability, lag criteria)
  4. zero + sign identification (ARRW 2018): IRFs with parameter uncertainty,
     plus a point-parameter run whose Fry-Pagan median-target rotation gives a
     single coherent impact matrix for the variance and historical decompositions
  5. save numerical outputs to ``outputs/``

All settings come from a config file in this folder: ``config.yaml`` (v2,
headline, with the sovereign CDS) by default, or another one via ``--config``
(``config_v1_no_cds.yaml`` is the 11-variable comparison). ``--set`` overrides
single settings for sensitivity runs and ``--tag`` names their output folder.
Outputs go to ``outputs/<version>[_<tag>]/``.

Run from the repository root:
    .venv/bin/python scripts/applications/idr_usd_determinants_bvar/replicate.py
    .venv/bin/python scripts/applications/idr_usd_determinants_bvar/replicate.py --config config_v1_no_cds.yaml
    .venv/bin/python scripts/applications/idr_usd_determinants_bvar/replicate.py --set model.prior.lambda_1=0.1 --tag lambda1_0.1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent.parent.parent
OUTPUTS = HERE / "outputs"
sys.path.insert(0, str(HERE.parent.parent))

import lib  # noqa: E402

RAW_COLUMNS = ["us2y", "vix", "usd_broad", "ctot", "rgdp", "ngdp", "cpi", "bi_rate",
               "bop_debt", "bop_equity", "idr_usd", "reserves", "cds_5y"]


def load_config(name: str = "config.yaml", overrides: list[str] | None = None) -> dict:
    """Read a config file from this folder and apply ``dotted.key=value`` overrides."""
    cfg = yaml.safe_load((HERE / name).read_text(encoding="utf-8"))
    for item in overrides or []:
        key, _, value = item.partition("=")
        node = cfg
        *parents, leaf = key.split(".")
        for k in parents:
            node = node[k]
        if leaf not in node:
            raise KeyError(f"override {key!r}: no such setting")
        node[leaf] = yaml.safe_load(value)
    return cfg


# ---------------------------------------------------------------------------
# 1. Data
# ---------------------------------------------------------------------------

def splice_policy_rate(rate: pd.Series, switch_month: str, shift_pp: float) -> pd.Series:
    """Shift quarterly-average policy rate for months before the instrument switch.

    The index is the quarter's last month; a quarter containing k pre-switch
    months (of 3) is shifted by k/3 * shift_pp.
    """
    switch = pd.Period(switch_month, "M")
    out = rate.copy()
    for ts in rate.index:
        last = pd.Period(ts, "M")
        months = [last - 2, last - 1, last]
        k = sum(m < switch for m in months)
        out[ts] = rate[ts] + shift_pp * k / 3.0
    return out


def seasonally_adjust_log(level100: pd.Series) -> pd.Series:
    """Remove deterministic quarterly seasonality from 100*log level via its first difference."""
    d = level100.diff()
    q = d.index.quarter
    seasonal = d.groupby(q).transform("mean") - d.mean()
    d_sa = (d - seasonal).fillna(0.0)
    return level100.iloc[0] + d_sa.cumsum()


def build_data(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    dc = cfg["data"]
    raw = lib.load_dataset(source=dc["source"], series={c: c for c in RAW_COLUMNS},
                           start=dc["sample_start"], end=dc["sample_end"])
    cols = {}
    for v in dc["variables"]:
        kind, _, src = v["build"].partition(":")
        if kind == "level":
            cols[v["name"]] = raw[src]
        elif kind == "log100":
            cols[v["name"]] = 100.0 * np.log(raw[src])
        elif kind == "cpi_sa":
            cols[v["name"]] = seasonally_adjust_log(100.0 * np.log(raw["cpi"]))
        elif kind == "bi_rate_spliced":
            sp = dc["bi_rate_splice"]
            cols[v["name"]] = splice_policy_rate(raw["bi_rate"], sp["switch_month"], sp["shift_pp"])
        elif kind == "flow_pct_gdp":
            ngdp_usd_mn = raw["ngdp"] / raw["idr_usd"]          # ngdp in millions of IDR
            cols[v["name"]] = raw[src] / 1e6 / ngdp_usd_mn * 100.0  # flows in USD
        else:
            raise ValueError(f"unknown build rule {v['build']!r}")
    data = pd.DataFrame(cols)[[v["name"] for v in dc["variables"]]]
    if data.isna().any().any():
        raise ValueError(f"missing values in model data:\n{data.isna().sum()}")
    return data, raw


# ---------------------------------------------------------------------------
# 2-3. Estimation and diagnostics
# ---------------------------------------------------------------------------

def estimate(cfg: dict, data: pd.DataFrame):
    pc = cfg["model"]["prior"]
    prior = lib.MinnesotaPrior(
        lambda_1=pc["lambda_1"], lambda_2=pc["lambda_2"], lambda_3=pc["lambda_3"],
        lambda_4=pc["lambda_4"], mu=pc["mu"], delta=pc["delta"],
        lambda_bex=pc["lambda_bex"],
        rw_deltas=[float(v["rw_delta"]) for v in cfg["data"]["variables"]],
    )
    return lib.fit_minnesota_bvar(data, lags=cfg["model"]["lags"], prior=prior,
                                  exogenous_block=cfg["model"]["exogenous_block"])


# ---------------------------------------------------------------------------
# 4. Identification
# ---------------------------------------------------------------------------

def restrictions(cfg: dict) -> tuple[dict, dict]:
    """Sign and zero restrictions from the config.

    Domestic shocks: their signs, zero impact on the whole foreign block, plus
    any ``extra_zero_impact`` variables. Foreign block, by ``foreign_scheme``:
    ``recursive`` (default): own-sign normalisation and zeros on the foreign
    variables ordered before each shock; ``signs``: the sign patterns in
    ``foreign_shocks_signs``, no zeros inside the foreign block.
    """
    ic = cfg["identification"]
    foreign = cfg["model"]["exogenous_block"]
    extra = ic.get("extra_zero_impact") or {}
    unknown = set(extra) - set(ic["domestic_shocks"])
    if unknown:
        raise ValueError(f"extra_zero_impact names unknown domestic shocks: {sorted(unknown)}")
    signs: dict[str, dict[str, int]] = {}
    zeros: dict[str, list[dict]] = {}
    for shock, s in ic["domestic_shocks"].items():
        signs[shock] = {k: int(v) for k, v in s.items()}
        zeros[shock] = [{"variable": f, "horizon": 0} for f in foreign + list(extra.get(shock, []))]
    scheme = ic.get("foreign_scheme", "recursive")
    if scheme == "recursive":
        for i, (shock, s) in enumerate(ic["foreign_shocks"].items()):
            signs[shock] = {k: int(v) for k, v in s.items()}
            if i > 0:
                zeros[shock] = [{"variable": f, "horizon": 0} for f in foreign[:i]]
    elif scheme == "signs":
        for shock, s in ic["foreign_shocks_signs"].items():
            signs[shock] = {k: int(v) for k, v in s.items()}
    else:
        raise ValueError(f"unknown foreign_scheme {scheme!r}")
    n_vars = len(cfg["data"]["variables"])
    if len(signs) != n_vars:
        raise ValueError(f"{len(signs)} shocks named for {n_vars} variables: name every shock")
    return signs, zeros


def identify(cfg: dict, fit, parameter_uncertainty: bool, seed: int):
    """Zero + sign identification; also returns the accepted IRF draws.

    ``lib.zero_sign_restricted_irf`` keeps only quantiles of the accepted
    draws. The draws are captured here, at the hand-off to
    ``IRFContainer.from_draws``, so variance shares can be summarised across
    draws rather than at a single rotation.
    """
    ic = cfg["identification"]
    signs, zeros = restrictions(cfg)
    captured: dict[str, np.ndarray] = {}
    original = lib.IRFContainer.from_draws

    def _capture(draws, *args, **kwargs):
        captured["draws"] = np.asarray(draws)
        return original(draws, *args, **kwargs)

    lib.IRFContainer.from_draws = staticmethod(_capture)
    try:
        irf = lib.zero_sign_restricted_irf(
            fit, horizon=cfg["irf"]["horizon"], sign_restrictions=signs,
            zero_restrictions=zeros, restriction_horizons=ic["restriction_horizons"],
            target_accepted=ic["target_accepted"], max_rotations=ic["max_rotations"],
            seed=seed, parameter_uncertainty=parameter_uncertainty,
            n_param_draws=ic["n_param_draws"] if parameter_uncertainty else None,
        )
    finally:
        lib.IRFContainer.from_draws = original
    return irf, captured["draws"]


def fevd_from_draws(draws: np.ndarray, horizons: list[int]) -> dict[int, np.ndarray]:
    """Variance shares per accepted draw, Lutkepohl convention (H terms, h=1 is impact).

    Every shock in the system is identified (unit variance, Q orthogonal), so
    the squared responses of all shocks add up to the forecast-error variance.
    Returns {H: array (n_draws, n_vars, n_shocks)}.
    """
    cum = np.cumsum(draws ** 2, axis=1)                  # (D, H+1, n, n)
    out = {}
    for h in horizons:
        num = cum[:, h - 1]
        out[h] = num / num.sum(axis=2, keepdims=True)
    return out


def decompositions(cfg: dict, fit, irf_point) -> dict:
    """FEVD and historical decomposition at the Fry-Pagan median-target rotation."""
    mt = irf_point.metadata["median_target"]
    A0 = np.asarray(mt["irf"])[0]                       # (n, n) impact matrix
    shocks = list(irf_point.shock_names)
    names = list(fit.variable_names)
    fevd = {}
    for h in cfg["fevd_horizons"]:
        S = lib.structural_fevd(fit, A0, horizon=h, shock_names=shocks)
        fevd[h] = pd.DataFrame(S, index=names, columns=shocks)
    hd = lib.historical_decomposition(fit, A0, shock_names=shocks)
    return {"A0": A0, "fevd": fevd, "hd": hd, "median_target": mt}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a setting, e.g. model.prior.lambda_1=0.1")
    ap.add_argument("--tag", default="", help="suffix for the output folder of a sensitivity run")
    args = ap.parse_args()
    if args.set and not args.tag:
        ap.error("--set needs --tag so a sensitivity run does not overwrite the baseline outputs")
    cfg = load_config(args.config, args.set)
    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    config_sha = hashlib.sha256((HERE / args.config).read_bytes()).hexdigest()
    seed = cfg["application"]["random_seed"]
    np.random.seed(seed)
    run_name = cfg["application"]["version"] + (f"_{args.tag}" if args.tag else "")
    OUT = OUTPUTS / run_name
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"== {cfg['application']['title']} [{run_name}]")

    print("[1/4] data")
    data, raw = build_data(cfg)
    data.to_csv(OUT / "model_data.csv")
    print(f"      {data.shape[1]} variables, {data.index[0]:%Y-%m} -> {data.index[-1]:%Y-%m} (T={len(data)})")

    print("[2/4] estimation + diagnostics")
    fit = estimate(cfg, data)
    diag = lib.diagnostics(fit, max_lag_search=cfg["model"]["max_lag_search"], lb_lags=8, arch_lags=4)
    print(diag.summary())
    max_eig = float(lib.max_eigenvalue_modulus(fit.lag_matrices()))
    print(f"      max companion eigenvalue: {max_eig:.4f}")

    print("[3/4] identification: IRFs with parameter uncertainty")
    irf_bands, band_draws = identify(cfg, fit, parameter_uncertainty=True, seed=seed)
    m = irf_bands.metadata
    print(f"      accepted {m['n_accepted']}/{m['n_attempted']} (rate {m['acceptance_rate']:.4f})")
    print("[4/4] identification at point parameters -> FEVD + historical decomposition")
    irf_point, point_draws = identify(cfg, fit, parameter_uncertainty=False, seed=seed + 1)
    m2 = irf_point.metadata
    print(f"      accepted {m2['n_accepted']}/{m2['n_attempted']} (rate {m2['acceptance_rate']:.4f})")
    dec = decompositions(cfg, fit, irf_point)

    # ---- save numerical outputs
    irf_bands.save_snapshot(str(OUT / "irf_bands.json"))
    # accepted draws (float32) for per-draw normalisations, e.g. a 25 bp BI hike
    np.savez_compressed(OUT / "irf_draws.npz", bands=band_draws.astype(np.float32),
                        point=point_draws.astype(np.float32),
                        variables=np.array(fit.variable_names), shocks=np.array(irf_bands.shock_names))
    irf_point.save_snapshot(str(OUT / "irf_point_params.json"))
    for h, df in dec["fevd"].items():
        df.to_csv(OUT / f"fevd_h{h}.csv")                # at the median-target rotation
    # variance shares across accepted draws (parameter + rotation uncertainty)
    names, shocks = list(fit.variable_names), list(irf_bands.shock_names)
    for h, shares in fevd_from_draws(band_draws, cfg["fevd_horizons"]).items():
        rows = []
        for i, v in enumerate(names):
            for j, s in enumerate(shocks):
                q = np.percentile(100 * shares[:, i, j], [5, 16, 50, 84, 95])
                rows.append({"variable": v, "shock": s, "p5": q[0], "p16": q[1], "median": q[2], "p84": q[3], "p95": q[4]})
        pd.DataFrame(rows).to_csv(OUT / f"fevd_draws_h{h}.csv", index=False)
    hd = dec["hd"]
    for shock, df in hd.shocks.items():
        df.to_csv(OUT / f"hd_{shock}.csv")
    hd.deterministic_plus_initial.to_csv(OUT / "hd_deterministic_plus_initial.csv")
    pd.DataFrame(dec["A0"], index=fit.variable_names, columns=irf_point.shock_names).to_csv(OUT / "impact_matrix_median_target.csv")
    run_log = {
        "run_at": datetime.now(timezone.utc).isoformat(),
        "script": str(Path(__file__).relative_to(PROJECT_ROOT)),
        "script_sha256": script_sha,
        "config": args.config, "overrides": args.set,
        "config_sha256": config_sha,
        "data_source": raw.attrs.get("source"),
        "sample": [f"{data.index[0]:%Y-%m}", f"{data.index[-1]:%Y-%m}"], "T": len(data),
        "lags": fit.p, "max_eig": max_eig,
        "diagnostics": diag.to_log_dict(),
        "identification_bands": {k: v for k, v in m.items() if k != "median_target"},
        "identification_point": {k: v for k, v in m2.items() if k != "median_target"},
        "median_target_distance": dec["median_target"]["distance"],
    }
    (OUT / "research_log.json").write_text(json.dumps(run_log, indent=2, default=str))
    print(f"\nOutputs written to {OUT.relative_to(PROJECT_ROOT)}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
