"""Expanding estimates of Jarocinski–Karadi (2020) surprises for forecasting.

See https://github.com/marekjarocinski/jkshocks_update_fed (code/main.m,
mypc.m, signrestr_median.m). Use the raw event surprises, never the ex-post
rotation for prediction. This is a pseudo-real-time reconstruction, since
the source file itself is a single vintage.
"""
from pathlib import Path

import numpy as np
import pandas as pd

RATES = ["MP1", "FF4", "ED2", "ED3", "ED4"]
# Upstream forms the post-event median in [t+15,t+25) minutes, with
# up to 24 hours of extension for sparse trading. No per-event end stamps.
DELAY = pd.Timedelta(days=1, minutes=25)


def read_events(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path, usecols=["start", *RATES, "SP500"], parse_dates=["start"])
    events = raw.set_index("start").sort_index().loc["1990":]
    events.index = events.index.tz_localize("America/New_York").tz_convert("UTC")
    if events.index.has_duplicates or events.index.hasnans:
        raise ValueError("invalid or duplicate Fed event timestamps")
    return events


def decompose(events: pd.DataFrame) -> np.ndarray:
    """Uncentred, standardized PC1 scaled to ED4, then the median rotation."""
    rates = events[RATES]
    x = rates.fillna(0).to_numpy(float, copy=True)
    sd = x.std(axis=0, ddof=1)
    if not (sd > 0).all():
        raise ValueError("insufficient variation in interest-rate surprises")
    x /= sd
    v = np.linalg.svd(x, full_matrices=False)[2][0]
    pc = x @ (v * np.sign(v[np.argmax(abs(v))]))
    pc[rates.isna().all(axis=1)] = np.nan
    pc = np.round(pc * (rates.ED4.std() / np.nanstd(pc, ddof=1)), 8)
    matrix = np.column_stack([pc, events.SP500])
    valid = np.isfinite(matrix).all(axis=1)
    if np.linalg.matrix_rank(matrix[valid]) < 2:
        raise ValueError("nonidentified Fed shock rotation")
    q, r = np.linalg.qr(matrix[valid])
    sign = np.sign(np.diag(r))
    q *= sign
    r *= sign[:, None]
    angle = 0.5 * np.arctan2(r[1, 1], -r[0, 1])
    c, s = np.cos(angle), np.sin(angle)
    result = np.zeros_like(matrix)  # upstream convention for missing surprises
    result[valid] = (q @ np.array([[c, s], [-s, c]])) * (r[0, 0] * np.array([c, s]))
    return result.round(8)


def recursive(events: pd.DataFrame, through: pd.Timestamp) -> pd.DataFrame:
    """Freeze each event's estimate at its first availability. Never revise it."""
    if not events.index.is_monotonic_increasing or not events.index.is_unique:
        raise ValueError("expected strictly increasing Fed event times")
    known = events.loc[events.index + DELAY <= through]
    # Initial estimation sample ends years before the first daily forecast.
    rows = [(known.index[i] + DELAY, *decompose(known.iloc[:i + 1])[-1])
            for i in range(29, len(known))]
    if not rows:
        raise ValueError("need at least 30 known events to initialize the Fed predictors")
    return pd.DataFrame(rows, columns=["utc", "jk_mp_median", "jk_cbi_median"])


def audit(events: pd.DataFrame, published: pd.DataFrame) -> dict:
    """Reproduce the Appendix C vintage check, fixed at September 2026."""
    events = events.loc[:"2026-09-16"]
    ref = published.loc[events.index, ["MP_median", "CBI_median"]].to_numpy()
    full = decompose(events)
    past = events.loc[:"2019"]
    diff = (decompose(past) - full[:len(past)])[past.index.year >= 2008]
    return {"events": len(events), "max_abs_replication_error": float(abs(full - ref).max()),
            "events_2008_2019": len(diff),
            "revised_pairs": int((abs(diff) > 1e-7).any(axis=1).sum()),
            "max_mp_revision_bp": float(100 * abs(diff[:, 0]).max())}


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Validate the September 2026 Fed shock vintage")
    parser.add_argument("surprises", type=Path)
    parser.add_argument("published", type=Path)
    args = parser.parse_args()
    published = pd.read_csv(args.published, parse_dates=["start"]).set_index("start")
    published.index = published.index.tz_localize("America/New_York").tz_convert("UTC")
    print(json.dumps(audit(read_events(args.surprises), published), indent=2))
