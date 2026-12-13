"""Block E: registered forecasts from the last origin of each clock.

The official point forecast is the random walk (no challenger passed the
pre-registered headline rule in block A). Each horizon's band comes from the
method with the lowest mean CRPS for the random walk over the evaluation sample
(block B). The challengers' forecasts are registered as shadow forecasts; the
promotion rule in config.yaml decides when one may replace the random walk.

Targets are the h-th fixing after the origin on that clock's own calendar.
The indicative date counts weekdays only (holidays move it). Horizons whose
indicative date is not after the registration date are kept in the file but
marked registered = False, because their outcome may already be public.

Usage:  block_e_register.py            write register/<date>_{csv,json}
        block_e_register.py --score F  score a register file against the staged data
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402
from block_a_point import MODELS  # noqa: E402
from block_b_density import METHODS, TAU, quantile_rows  # noqa: E402

REG = HERE / "register"
QS = [0.025, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.975]
IQ = [int(np.argmin(np.abs(TAU - q))) for q in QS]


def band_choice() -> pd.DataFrame:
    b = pd.read_csv(C.OUT / "b_density_eval.csv")
    b = b[b["model"] == "rw"]
    idx = b.groupby(["clock", "h"])["crps"].idxmin()
    return b.loc[idx, ["clock", "h", "method", "crps", "cov80", "cov95", "n"]].reset_index(drop=True)


def build(now: datetime) -> pd.DataFrame:
    choice = band_choice()
    rows = []
    for clock in ("ecb", "jisdor"):
        F = pd.read_csv(C.OUT / f"a_forecasts_{clock}.csv.gz", parse_dates=["date"])
        t_last = int(F["t"].max())
        origin = F.loc[F["t"] == t_last, "date"].iloc[0]
        P = C.build_panel(clock)
        s_last = float(P["s"].iloc[t_last])
        Fd = F[F["model"].isin(C.cfg()["density"]["models"])]
        S = quantile_rows(clock, Fd, keep={t_last})
        kept = S.attrs["kept"]
        for h in C.H:
            target = origin + pd.offsets.BDay(h)
            reg = bool(target.date() > now.date())
            meth = choice[(choice["clock"] == clock) & (choice["h"] == h)]["method"].iloc[0]
            for m in MODELS:
                f = F[(F["t"] == t_last) & (F["h"] == h) & (F["model"] == m)].iloc[0]
                r = dict(clock=clock, origin=str(origin.date()), origin_level=round(np.exp(s_last), 4), h=h,
                         indicative_target=str(target.date()), registered=reg,
                         role="official" if m == "rw" else "shadow", model=m,
                         point=round(float(np.exp(s_last + f["f"])), 2), fallback=bool(f["fallback"]),
                         band_method="", **{f"q{int(1000 * q):03d}": np.nan for q in QS})
                if m in C.cfg()["density"]["models"]:
                    q = kept[(m, h, t_last, meth)]
                    r["band_method"] = meth
                    for qq, i in zip(QS, IQ):
                        r[f"q{int(1000 * qq):03d}"] = round(float(np.exp(s_last + q[i])), 2)
                rows.append(r)
    return pd.DataFrame(rows), choice


def write() -> dict:
    now = datetime.now(timezone.utc).replace(microsecond=0)
    R, choice = build(now)
    REG.mkdir(exist_ok=True)
    stem = f"register_{now.date()}"
    csv = REG / f"{stem}.csv"
    R.to_csv(csv, index=False)
    digest = hashlib.sha256(csv.read_bytes()).hexdigest()
    meta = {
        "created_utc": now.isoformat().replace("+00:00", "Z"),
        "file": csv.name, "sha256": digest,
        "information_set": {c: R[R["clock"] == c]["origin"].iloc[0] for c in ("ecb", "jisdor")},
        "targets": "h-th fixing after the origin on the clock's own calendar (ECB reference rate cross via BIS; JISDOR)",
        "official_point": "random walk (no challenger passed the headline rule)",
        "band_rule": C.cfg()["register"]["band_rule"],
        "band_choice": choice.to_dict(orient="records"),
        "promotion_rule": C.cfg()["register"]["promotion"],
        "not_registered": "horizons whose indicative target date is on or before the registration date",
    }
    (REG / f"{stem}.json").write_text(json.dumps(meta, indent=1))
    return meta


def score(path: Path) -> pd.DataFrame:
    """Score a register against the staged data (targets counted in fixings)."""
    R = pd.read_csv(path)
    series = {"ecb": np.log(C.load_ecb()["IDR"]), "jisdor": np.log(C.load_jisdor())}
    out = []
    for _, r in R[R["registered"]].iterrows():
        s = series[r["clock"]]
        k = s.index.get_loc(pd.Timestamp(r["origin"])) + int(r["h"])
        if k >= len(s):
            continue
        y = float(np.exp(s.iloc[k]))
        out.append(dict(clock=r["clock"], h=r["h"], model=r["model"], target_date=str(s.index[k].date()),
                        actual=y, point=r["point"], abs_log_err=abs(np.log(y / r["point"])),
                        in95=(r["q025"] <= y <= r["q975"]) if np.isfinite(r["q025"]) else np.nan))
    return pd.DataFrame(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--score", type=Path)
    a = ap.parse_args()
    if a.score:
        S = score(a.score)
        print(S.to_string() if len(S) else "No registered target has been observed in the staged data yet.")
    else:
        print(json.dumps(write(), indent=1))
