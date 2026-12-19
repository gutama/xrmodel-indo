"""Block E: prospective forecasts from the last origin of each clock.

The official point forecast remains the random walk pending promotion. Each horizon's band comes from the
method with the lowest mean CRPS for the random walk over the evaluation sample
(block B). The challengers' forecasts are registered as shadow forecasts; the
promotion rule in config.yaml decides when one may replace the random walk.

Targets are the h-th fixing after the origin on that clock's own calendar.
The indicative date counts weekdays only (holidays move it). Horizons whose
indicative date is not after the registration date are kept in the file but
marked registered = False, because their outcome may already be public.

Usage:  block_e_register.py            write register/register_<UTC timestamp>.{csv,json}
        block_e_register.py --score F  score a register file against the staged data
"""
from __future__ import annotations

import argparse
import hashlib
import io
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
from block_b_density import TAU, quantile_rows  # noqa: E402

REG = HERE / "register"
QS = [0.025, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.975]
IQ = [int(np.argmin(np.abs(TAU - q))) for q in QS]


def band_choice() -> pd.DataFrame:
    b = pd.read_csv(C.OUT / "b_density_eval.csv")
    b = b[b["model"] == "rw"]
    idx = b.groupby(["clock", "h"])["crps"].idxmin()
    return b.loc[idx, ["clock", "h", "method", "crps", "cov80", "cov95", "n"]].reset_index(drop=True)


def build(now: datetime) -> tuple[pd.DataFrame, pd.DataFrame]:
    choice = band_choice()
    rows = []
    for clock in ("ecb", "jisdor"):
        F = pd.read_csv(C.OUT / f"a_forecasts_{clock}.csv.gz", parse_dates=["date"])
        t_last = int(F["t"].max())
        origin = F.loc[F["t"] == t_last, "date"].iloc[0]
        P = C.build_panel(clock)
        s_last = float(P["s"].iloc[t_last])
        if t_last != len(P) - 1 or origin != P.index[-1]:
            raise ValueError("staged fixings differ from block A, rerun A and B")
        S = quantile_rows(clock, F, keep={t_last}, register_only=True)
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
                q = kept[(m, h, t_last, meth)]
                if not np.isfinite(q).all() or np.any(np.diff(q) < 0):
                    raise ValueError(f"invalid quantiles for {clock}/{m}/{h}")
                r["band_method"] = meth
                for qq, i in zip(QS, IQ):
                    r[f"q{int(1000 * qq):03d}"] = round(float(np.exp(s_last + q[i])), 2)
                rows.append(r)
    return pd.DataFrame(rows), choice


def write() -> dict:
    R, choice = build(datetime.now(timezone.utc))
    now = datetime.now(timezone.utc)
    R["registered"] = pd.to_datetime(R.indicative_target).dt.date > now.date()
    REG.mkdir(exist_ok=True)
    stem = now.strftime("register_%Y-%m-%dT%H%M%S%fZ")
    csv = REG / f"{stem}.csv"
    payload = R.to_csv(index=False).encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()
    meta = {
        "created_utc": now.isoformat().replace("+00:00", "Z"),
        "file": csv.name, "sha256": digest,
        "information_set": {c: R[R["clock"] == c]["origin"].iloc[0] for c in ("ecb", "jisdor")},
        "targets": "h-th fixing after the origin on the clock's own calendar (ECB reference rate cross via BIS; JISDOR)",
        "official_point": "random walk pending prospective promotion",
        "version": 2,
        "shadow_bands": "RW-selected method with model-specific residual histories",
        "fed_inputs": "expanding event estimates with 24h25m delay",
        "band_rule": C.cfg()["register"]["band_rule"],
        "band_choice": choice.to_dict(orient="records"),
        "promotion_rule": C.cfg()["register"]["promotion"],
        "not_registered": "horizons whose indicative target date is on or before the registration date",
    }
    # Exclusive creation also protects two processes with the same timestamp.
    with csv.open("xb") as file:
        file.write(payload)
    try:
        with csv.with_suffix(".json").open("x", encoding="utf-8") as file:
            json.dump(meta, file, indent=1)
    except Exception:
        csv.unlink()
        raise
    return meta


def read_verified(path: Path) -> pd.DataFrame:
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    payload = path.read_bytes()
    if meta["file"] != path.name or hashlib.sha256(payload).hexdigest() != meta["sha256"]:
        raise ValueError(f"register filename or SHA-256 mismatch: {path}")
    return pd.read_csv(io.BytesIO(payload))


def score(path: Path) -> pd.DataFrame:
    """Score a register against the staged data (targets counted in fixings)."""
    R = read_verified(path)
    series = {"ecb": C.load_ecb()["IDR"], "jisdor": C.load_jisdor()}
    out = []
    for _, r in R[R["registered"]].iterrows():
        s = series[r["clock"]]
        k = s.index.get_loc(pd.Timestamp(r["origin"])) + int(r["h"])
        if k >= len(s):
            continue
        y = float(s.iloc[k])
        out.append(dict(clock=r["clock"], origin=r["origin"], h=r["h"], model=r["model"], target_date=str(s.index[k].date()),
                        actual=y, point=r["point"], log_err=np.log(y / r["point"]),
                        abs_log_err=abs(np.log(y / r["point"])),
                        in95=(r["q025"] <= y <= r["q975"]) if np.isfinite(r["q025"]) else np.nan))
    return pd.DataFrame(out)


def promotion(paths) -> pd.DataFrame:
    """Evaluate the rule without counting repeat registrations as new origins."""
    paths = sorted(paths, key=lambda p: pd.Timestamp(json.loads(p.with_suffix(".json").read_text())["created_utc"]))
    if not paths:
        return pd.DataFrame()
    scores = pd.concat([score(p) for p in paths], ignore_index=True)
    if scores.empty:
        return scores
    scores = scores.drop_duplicates(["clock", "h", "origin", "model"]).sort_values("origin")
    out = []
    for (clock, h), group in scores.groupby(["clock", "h"]):
        rw = group[group.model == "rw"].set_index("origin").log_err
        for model, g in group[group.model != "rw"].groupby("model"):
            # Legacy forecasts without registered bands cannot enter the rule.
            g = g.dropna(subset=["in95"]).set_index("origin")
            if g.empty:
                continue
            err, base = g.log_err, rw.loc[g.index]
            relative = err.abs().mean() / base.abs().mean() if base.abs().mean() > 0 else np.nan
            p = C.dm_test(err.abs(), base.abs(), int(h))["p_one"]
            coverage = g.in95.astype(float).mean()
            ok = (len(g) >= 60 and relative <= 0.95 and p < 0.10 and
                  abs(err.mean()) <= abs(base.mean()) and 0.90 <= coverage <= 0.98)
            out.append(dict(clock=clock, h=h, model=model, n=len(g), rel_mae=relative,
                            dm_p_one=p, bias=err.mean(), rw_bias=base.mean(),
                            coverage=coverage, eligible=bool(ok)))
    return pd.DataFrame(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--score", type=Path)
    mode.add_argument("--promotion", nargs="+", type=Path)
    a = ap.parse_args()
    if a.score or a.promotion:
        S = score(a.score) if a.score else promotion(a.promotion)
        print(S.to_string() if len(S) else "No registered target has been observed in the staged data yet.")
    else:
        print(json.dumps(write(), indent=1))
