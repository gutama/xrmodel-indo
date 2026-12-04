"""
Re-run every sensitivity and robustness run that report.py reads.

The baseline (v2) and v1 come from replicate.py directly. This script runs:

  * fix A, fix B (joint) and the robustness runs, each as a replicate.py
    subprocess with --set overrides and a --tag (outputs/v2_<tag>/);
  * fix B sampled on the global block alone (outputs/v2_sens_foreign_signs_globalonly/).
    With the domestic restrictions dropped, about 6% of rotations are accepted
    instead of 0.007%, so the global shocks get 1,000 draws instead of 83. This
    is valid because block exogeneity and the zero restrictions make the global
    rotation independent of the domestic one, given the parameters; the joint
    run checks it.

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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--jobs", type=int, default=3, help="replicate.py runs at a time")
    ap.add_argument("--only", nargs="*", help=f"tags to run, from {list(JOBS) + [GLOBAL_ONLY]}")
    args = ap.parse_args()
    todo = args.only or list(JOBS) + [GLOBAL_ONLY]
    OUT.mkdir(exist_ok=True)
    unknown = set(todo) - set(JOBS) - {GLOBAL_ONLY}
    if unknown:
        ap.error(f"unknown tags: {sorted(unknown)}")
    if GLOBAL_ONLY in todo:
        run_global_only()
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
