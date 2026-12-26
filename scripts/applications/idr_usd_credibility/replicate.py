"""Run every block in parallel, then the post hoc checks, figures and tables (about a minute; fetch_data.py first)."""
import subprocess
import sys
from pathlib import Path

H = Path(__file__).resolve().parent
(H / "outputs").mkdir(exist_ok=True)
run = lambda fs: [p.wait() for p in [subprocess.Popen([sys.executable, "-I", str(H / f)]) for f in fs]]
if any(run(["power.py", "block1_mix.py", "block2_news.py", "block3_gap.py"])) or any(run(["posthoc.py"])) or any(run(["paper/make_figures.py"])):
    sys.exit("a step failed")
