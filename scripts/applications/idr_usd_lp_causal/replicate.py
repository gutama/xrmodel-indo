"""
Run every block of the USD/IDR local-projection and causal-inference study.

    .venv/bin/python -I scripts/applications/idr_usd_lp_causal/replicate.py [--only A,B,...]

Needs the staged data from fetch_data.py (data/staging/idr/lp/). Results go
to outputs/ (gitignored): tidy CSV tables and JSON diagnostics per block,
plus a run-level research_log.json with script hashes and timings.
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
    "A": ("block_a_fed", "Fed policy and information shocks: LP, LP-IV, AR sets"),
    "B": ("block_b_event", "Daily FOMC event study"),
    "C": ("block_c_state", "State-dependent LP"),
    "D": ("block_d_bi", "BI policy-rule shocks"),
    "E": ("block_e_dndf", "DNDF synthetic control and DiD"),
}


def main() -> int:
    only = None
    if "--only" in sys.argv:
        only = sys.argv[sys.argv.index("--only") + 1].upper().split(",")
    cfg = C.load_config()
    log = {"run_id": cfg["run"]["id"], "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "config_sha256": hashlib.sha256((HERE / "config.yaml").read_bytes()).hexdigest(),
           "blocks": {}}
    for key, (mod_name, title) in BLOCKS.items():
        if only and key not in only:
            continue
        print(f"[{key}] {title} ...", flush=True)
        t0 = time.time()
        mod = __import__(mod_name)
        mod.run(cfg)
        log["blocks"][key] = {
            "module": f"{mod_name}.py",
            "sha256": hashlib.sha256((HERE / f"{mod_name}.py").read_bytes()).hexdigest(),
            "seconds": round(time.time() - t0, 1),
        }
        print(f"    done in {log['blocks'][key]['seconds']} s")
    log["finished"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    C.write_json(C.OUT / "research_log.json", log)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
