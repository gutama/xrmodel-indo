"""
Run the blocks of the real-time USD/IDR forecasting study.

    .venv/bin/python -I scripts/applications/idr_usd_forecast_realtime/replicate.py [--only A,B,...] [--register]

Needs the staged data from fetch_data.py (data/staging/idr/fc/). Results go to
outputs/recursive/ (gitignored): forecasts, tidy evaluation tables and JSON diagnostics per
block, plus replicate_log.json with script hashes and timings.

Block E (registered forecasts) writes a new file to register/ and is run only
with --register, so that a rerun never overwrites an earlier registration.
Order matters: B needs A's forecasts and E needs A and B.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import common as C  # noqa: E402

BLOCKS = {
    "A": ("block_a_point", "Point forecasts on two clocks (13 models, 6 horizons)"),
    "B": ("block_b_density", "Bands around the random walk and the combination"),
    "C": ("block_c_clocks", "Two clocks: variance split, pass-through, nowcast, FOMC"),
    "D": ("block_d_bvar", "Monthly Minnesota BVAR with a ragged edge"),
}


def main() -> int:
    only = None
    if "--only" in sys.argv:
        only = sys.argv[sys.argv.index("--only") + 1].upper().split(",")
    C.OUT.mkdir(parents=True, exist_ok=True)
    if not only or set(only).intersection({"A", "C"}):
        (C.OUT / "robustness.tex").unlink(missing_ok=True)
    log = {"run_id": C.cfg()["run"]["id"], "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "config_sha256": hashlib.sha256((HERE / "config.yaml").read_bytes()).hexdigest(),
           "common_sha256": hashlib.sha256((HERE / "common.py").read_bytes()).hexdigest(), "blocks": {}}
    log["source_hashes"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in (HERE / "fed_shocks.py", C.staging() / "raw_fomc_surprises_jk.csv")
                            if p.exists()}
    todo = dict(BLOCKS)
    if "--register" in sys.argv:
        todo["E"] = ("block_e_register", "Registered forecasts")
    for key, (mod_name, title) in todo.items():
        if only and key not in only:
            continue
        print(f"[{key}] {title} ...", flush=True)
        t0 = time.time()
        mod = __import__(mod_name)
        mod.write() if key == "E" else mod.run()
        log["blocks"][key] = {"module": f"{mod_name}.py",
                              "sha256": hashlib.sha256((HERE / f"{mod_name}.py").read_bytes()).hexdigest(),
                              "seconds": round(time.time() - t0, 1)}
        print(f"    done in {log['blocks'][key]['seconds']} s", flush=True)
    if {"A", "C"} <= log["blocks"].keys():
        import robustness
        robustness.render()
    log["finished"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    (C.OUT / "replicate_log.json").write_text(json.dumps(log, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
