"""Run every block, then the figures and tables. About one minute (fetch_data.py first)."""
import subprocess
import sys
from pathlib import Path

H = Path(__file__).resolve().parent
(H / "outputs").mkdir(exist_ok=True)
first = [subprocess.Popen([sys.executable, "-I", str(H / f)]) for f in ("block_a_diagnosis.py", "block_b_measures.py", "block_c_anchor.py")]
if any([p.wait() for p in first]):
    sys.exit("a block failed")
for f in ("block_d_posthoc.py", "paper/make_figures.py"):
    subprocess.run([sys.executable, "-I", str(H / f)], check=True)
