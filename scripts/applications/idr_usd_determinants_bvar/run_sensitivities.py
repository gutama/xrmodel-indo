"""
Re-run every sensitivity and robustness run that report.py reads.

The baseline (v2) and v1 come from replicate.py directly. This script runs:

  * fix A, fix B (joint) and the robustness runs, each as a replicate.py
    subprocess with --set overrides and a --tag (outputs/v2_<tag>/);
  * fix B sampled on the global block alone (outputs/v2_sens_foreign_signs_globalonly/).
    With the domestic restrictions dropped, about 6% of rotations are accepted
    instead of 0.004%, so the global shocks get 1,000 draws instead of 83. Given
    the parameters, the global rotation is independent of the domestic one, but
    this run weights parameter draws by the global acceptance rate only, not by
    the joint one, so it approximates the joint posterior rather than matching it;
  * fix B on the joint posterior, matched to the baseline's accepted draws
    (outputs/v2_sens_foreign_signs_matched/; see run_fixb_matched). This is the
    fix B reported in the paper; it needs the baseline run (outputs/v2/) first.

Robustness runs use 500 draws. Run from the repository root:
    python scripts/applications/idr_usd_determinants_bvar/run_sensitivities.py [--jobs 3] [--only TAG ...]
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent.parent
OUT = HERE / "outputs"

ROB = ["--set", "identification.target_accepted=500"]
JOBS: dict[str, list[str]] = {
    # sensitivities (1,000 draws), reported alongside the unchanged baseline
    "sens_bi_timing": ["--set", "identification.extra_zero_impact={bi_tightening: [gdp, cpi]}"],
    "sens_foreign_signs": ["--set", "identification.foreign_scheme=signs"],
    # robustness (500 draws)
    "rob_lambda1_0.1": ROB + ["--set", "model.prior.lambda_1=0.1"],
    "rob_precovid": ROB + ["--set", "data.sample_end=2019-12-31"],
    "rob_lags1": ROB + ["--set", "model.lags=1"],
    "rob_lags3": ROB + ["--set", "model.lags=3"],
    "rob_vix_first": ROB + [
        "--set", "model.exogenous_block=[vix, us2y, usd, ctot]",
        "--set", "identification.foreign_shocks={global_risk: {vix: 1}, us_rate: {us2y: 1}, usd: {usd: 1}, commodity_tot: {ctot: 1}}"],
    # v2 has 12 variables, so the split adds a shock and drops other_domestic_3
    "rob_split_flows": ROB + ["--set", (
        "identification.domestic_shocks={bi_tightening: {bi_rate: 1, gdp: -1, cpi: -1}, "
        "bond_outflow: {bond_flow: -1, idr: 1}, equity_outflow: {eq_flow: -1, idr: 1}, "
        "domestic_demand: {gdp: 1, cpi: 1, bi_rate: 1}, domestic_supply: {gdp: 1, cpi: -1}, "
        "fx_sales: {reserves: -1, idr: -1}, other_domestic_1: {}, other_domestic_2: {}}")],
    "rob_reversed_domestic": ROB + ["--set", (
        "identification.domestic_shocks={other_domestic_3: {}, other_domestic_2: {}, other_domestic_1: {}, "
        "fx_sales: {reserves: -1, idr: -1}, domestic_supply: {gdp: 1, cpi: -1}, "
        "domestic_demand: {gdp: 1, cpi: 1, bi_rate: 1}, portfolio_outflow: {bond_flow: -1, eq_flow: -1, idr: 1}, "
        "bi_tightening: {bi_rate: 1, gdp: -1, cpi: -1}}")],
}
GLOBAL_ONLY = "sens_foreign_signs_globalonly"
MATCHED = "sens_foreign_signs_matched"
ROTATIONS_PER_DRAW = 100   # global rotations tried per baseline draw (about 6 accepted)


def run_global_only() -> None:
    """Fix B on the global block alone: domestic shocks left unrestricted (not identified)."""
    sys.path.insert(0, str(HERE))
    sys.path.insert(0, str(HERE.parent.parent))
    import replicate as R

    empty = "{" + ", ".join(f"{s}: {{}}" for s in
                            ["bi_tightening", "portfolio_outflow", "domestic_demand", "domestic_supply",
                             "fx_sales", "other_domestic_1", "other_domestic_2", "other_domestic_3"]) + "}"
    cfg = R.load_config("config.yaml", ["identification.foreign_scheme=signs",
                                        "identification.domestic_shocks=" + empty,
                                        "identification.max_rotations=200000"])
    data, _ = R.build_data(cfg)
    fit = R.estimate(cfg, data)
    out = OUT / f"v2_{GLOBAL_ONLY}"
    out.mkdir(parents=True, exist_ok=True)
    for uncertainty, seed, name in [(True, 11, "irf_bands.json"), (False, 12, "irf_point_params.json")]:
        irf, _ = R.identify(cfg, fit, uncertainty, seed)
        m = irf.metadata
        print(f"  {name}: accepted {m['n_accepted']}/{m['n_attempted']}", flush=True)
        irf.save_snapshot(out / name)
    print(f"Outputs written to {out.relative_to(ROOT)}/", flush=True)


def run_fixb_matched() -> None:
    """Fix B on the joint posterior, built from the baseline's accepted draws.

    The joint sampler cycles through the parameter draws and tries one rotation
    per attempt, so it accepts a parameter draw theta with probability
    a_G(theta) * a_D(theta): the global and domestic rotations are independent
    given theta, but both acceptance rates depend on it. run_global_only drops
    the a_D weight. Here it is kept. Fix B's domestic restrictions are the
    baseline's, so the baseline's accepted draws already have
    theta ~ p(theta) a_D(theta), and each carries the recursive global columns
    Psi_h(theta) P[:, global]. Fix B's global block is those columns times a
    Haar rotation Q_G in O(4); trying ROTATIONS_PER_DRAW rotations per draw and
    keeping those that pass fix B's global signs (with the library's per-column
    sign flip) weights theta by a_G(theta) too. The baseline's own-sign check on
    the recursive global shocks one quarter out would add a further weight on
    theta; the run checks that it passes for every parameter draw.
    """
    import numpy as np

    sys.path.insert(0, str(HERE))
    sys.path.insert(0, str(HERE.parent.parent))
    import lib
    import replicate as R
    from lib.var import extract_lag_matrices, ma_representation

    cfg = R.load_config("config.yaml", [])
    ic = cfg["identification"]
    base_dir = OUT / "v2"
    if not (base_dir / "irf_draws.npz").exists():
        raise SystemExit("run_fixb_matched needs the baseline draws: run replicate.py first")
    D = np.load(base_dir / "irf_draws.npz")["bands"].astype(float)      # (draws, H+1, n, m)
    base = lib.IRFContainer.load_snapshot(base_dir / "irf_bands.json")
    V, S = list(base.variable_names), list(base.shock_names)
    foreign = cfg["model"]["exogenous_block"]
    rec = list(ic["foreign_shocks"])
    k = len(foreign)
    if [V.index(v) for v in foreign] != list(range(k)) or \
            [list(ic["foreign_shocks"][r]) for r in rec] != [[v] for v in foreign]:
        raise SystemExit("matched fix B assumes the recursive foreign block comes first, in order")
    gcols = [S.index(r) for r in rec]
    dom = [s for s in S if s not in rec]
    dcols = [S.index(s) for s in dom]

    # Baseline own-sign check on the recursive global shocks, over all parameter draws
    data, _ = R.build_data(cfg)
    fit = R.estimate(cfg, data)
    pdraws = fit.parameter_draws(n_draws=ic["n_param_draws"], seed=cfg["application"]["random_seed"])
    n = len(V)
    passes = 0
    for Bd, Sd in pdraws:
        r1 = ma_representation(extract_lag_matrices(Bd, n, fit.p), 1)[1] @ np.linalg.cholesky(Sd)[:, :k]
        passes += all(r1[i, i] >= 0 for i in range(k))
    b_share = passes / len(pdraws)
    print(f"  baseline global sign check passes for {passes}/{len(pdraws)} parameter draws", flush=True)

    gsh = ic["foreign_shocks_signs"]
    names = list(gsh)
    sign = np.zeros((k, k))                     # [foreign variable, fix B shock]
    for c, s in enumerate(names):
        for v, sg in gsh[s].items():
            sign[foreign.index(v), c] = float(sg)
    restricted = sign != 0
    hr = ic["restriction_horizons"]
    rng = np.random.default_rng(cfg["application"]["random_seed"] + 2)
    blocks, counts = [], np.zeros(len(D), int)
    for j in range(len(D)):
        Q, Rr = np.linalg.qr(rng.standard_normal((ROTATIONS_PER_DRAW, k, k)))
        Q = Q * np.sign(np.diagonal(Rr, axis1=1, axis2=2))[:, None, :]   # Haar on O(k)
        G = D[j][:, :, gcols]                                             # (H+1, n, k)
        resp = np.einsum("hvi,mik->mhvk", G[:hr, :k, :], Q) * sign
        plus = np.all((resp >= 0) | ~restricted, axis=(1, 2))           # (rotations, shocks)
        minus = np.all((resp <= 0) | ~restricted, axis=(1, 2))
        ok = np.all(plus | minus, axis=1)
        if not ok.any():
            continue
        Qa = Q[ok] * np.where(plus, 1.0, -1.0)[ok][:, None, :]          # plus first, as the library does
        glob = np.einsum("hvi,mik->mhvk", G, Qa)
        domd = np.broadcast_to(D[j][None][..., dcols], glob.shape[:3] + (len(dcols),))
        blocks.append(np.concatenate([domd, glob], axis=3).astype(np.float32))
        counts[j] = ok.sum()
    draws = np.concatenate(blocks)
    w = counts / counts.sum()
    meta = {
        "method": "fix B matched to the baseline's accepted draws (joint posterior)",
        "identification": "zero_sign_restrictions",
        "n_accepted": int(len(draws)),
        "n_baseline_draws": int(len(D)),
        "rotations_per_draw": ROTATIONS_PER_DRAW,
        "acceptance_rate": float(len(draws) / (len(D) * ROTATIONS_PER_DRAW)),
        "effective_baseline_draws": float(1.0 / np.sum(w ** 2)),
        "baseline_global_sign_pass_share": float(b_share),
    }
    out = OUT / f"v2_{MATCHED}"
    out.mkdir(parents=True, exist_ok=True)
    lib.IRFContainer.from_draws(draws, V, dom + names, metadata=meta).save_snapshot(out / "irf_bands.json")
    print(f"  matched fix B: {len(draws)} draws over {np.count_nonzero(counts)} baseline draws "
          f"(acceptance {meta['acceptance_rate']:.2%}, effective {meta['effective_baseline_draws']:.0f})", flush=True)
    print(f"Outputs written to {out.relative_to(ROOT)}/", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--jobs", type=int, default=3, help="replicate.py runs at a time")
    ap.add_argument("--only", nargs="*", help=f"tags to run, from {list(JOBS) + [GLOBAL_ONLY, MATCHED]}")
    args = ap.parse_args()
    todo = args.only or list(JOBS) + [GLOBAL_ONLY, MATCHED]
    OUT.mkdir(exist_ok=True)
    unknown = set(todo) - set(JOBS) - {GLOBAL_ONLY, MATCHED}
    if unknown:
        ap.error(f"unknown tags: {sorted(unknown)}")
    if GLOBAL_ONLY in todo:
        run_global_only()
    if MATCHED in todo:
        run_fixb_matched()
    queue = [t for t in todo if t in JOBS]
    running: list[tuple[str, subprocess.Popen]] = []
    failed = []
    while queue or running:
        for t, p in running:
            if p.poll() is not None and p.returncode != 0:
                failed.append(t)
        running = [(t, p) for t, p in running if p.poll() is None]
        while queue and len(running) < args.jobs:
            tag = queue.pop(0)
            log = open(OUT / f"run_{tag}.log", "w")
            cmd = [sys.executable, str(HERE / "replicate.py"), *JOBS[tag], "--tag", tag]
            running.append((tag, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)))
            print(f"started {tag} (log: outputs/run_{tag}.log)", flush=True)
        time.sleep(10)
    print("failed: " + ", ".join(failed) if failed else "all runs finished")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
