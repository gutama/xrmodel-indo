"""Shared loaders. Estimators of the fourth study are imported, not copied."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
CFG = yaml.safe_load((HERE / "config.yaml").read_text())
ST = HERE.parents[2] / CFG["data"]["staging"]
OUT = HERE / "outputs"
sys.path.insert(1, str(HERE.parent / "idr_usd_appreciation_levers"))
import block_b_measures as S4B   # noqa: E402
import block_c_anchor as S4C     # noqa: E402
from common import holm          # noqa: E402,F401


def fx() -> pd.DataFrame:
    return 100 * np.log(pd.read_csv(ST / "fx_daily.csv", parse_dates=["date"]).set_index("date"))


def pval(t: float, sim: np.ndarray) -> float:
    """Two-sided, twice the smaller tail."""
    n = len(sim)
    return min(1.0, 2 * min(1 + (sim <= t).sum(), 1 + (sim >= t).sum()) / (n + 1))
