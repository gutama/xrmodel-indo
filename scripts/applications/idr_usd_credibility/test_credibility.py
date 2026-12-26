"""Offline tests on simulated data. Run: python -I test_credibility.py"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

import base as Z
import block1_mix as B1
import block2_news as B2
import block3_gap as B3


def monthly(rng, effect=0.0, G=16, T=264):
    """Panel in which a hike under pressure with rising claims adds `effect` over six months."""
    ix = pd.date_range("2001-01-01", periods=T, freq="MS")
    com = rng.normal(size=T)
    out = []
    for i in range(G):
        ds = com + rng.normal(size=T) * 2
        hike = rng.random(T) < .2
        cl = np.cumsum(np.repeat(rng.normal(size=T // 6 + 1), 6)[:T] * .15) + 20
        out.append(pd.DataFrame({"iso": f"C{i:02d}", "date": ix, "ds": ds, "rate": 5 + np.cumsum(hike * .25 - .05), "infl": rng.normal(size=T), "claims": cl, "m0": np.exp(np.arange(T) * .01), "gdp": 100.0, "hike": hike}))
    p = pd.concat(out, ignore_index=True)
    p["rate"] = p.groupby("iso").hike.transform(lambda h: 5 + (h * .25).cumsum())
    p["fx"] = np.exp(p.groupby("iso").ds.cumsum() / 100)
    if effect:
        d = B1.build(p)
        hit = d[(d.H > 0) & (d.P == 1) & (d.R == 1)]
        add = pd.Series(0.0, index=pd.MultiIndex.from_frame(p[["iso", "date"]]))
        for i, t in zip(hit.iso, hit.date):
            for k in range(1, 7):
                key = (i, t + pd.DateOffset(months=k))
                if key in add.index:
                    add[key] += effect / 6
        p["ds"] += add.to_numpy()
        p["fx"] = np.exp(p.groupby("iso").ds.cumsum() / 100)
    return p.drop(columns=["ds", "hike"])


class T(unittest.TestCase):
    def test_flags_are_known_in_time(self):
        p = monthly(np.random.default_rng(1), G=5)
        a = B1.build(p)
        cut = pd.Timestamp("2015-06-01")
        q = p.copy()
        q.loc[q.date > cut, "claims"] += 50
        b = B1.build(q)
        m = a.date <= cut
        pd.testing.assert_series_equal(a.R[m], b.R[m])
        r = a[(a.iso == "C01") & (a.date == cut)].iloc[0]
        s = p[p.iso == "C01"].set_index("date")
        self.assertAlmostEqual(r.y6, 100 * np.log(s.fx["2015-12-01"] / s.fx["2015-05-01"]))
        self.assertAlmostEqual(r.dep3, 100 * np.log(s.fx["2015-05-01"] / s.fx["2015-02-01"]))
        self.assertAlmostEqual(r["mix"], s.claims["2015-06-01"] - s.claims["2014-12-01"])

    def test_contrast_matches_dummy_ols(self):
        d = B1.build(monthly(np.random.default_rng(2), G=6))
        f = B1.fit(d, 3, 0, 0, "pressure")
        e = d.dropna(subset=["y3"])
        X = np.c_[B1.cells(e, scope="pressure"), B1.dummies(e)]
        b = np.linalg.lstsq(X, e.y3.to_numpy(), rcond=None)[0]
        self.assertAlmostEqual(f["theta"], b[0], places=6)
        self.assertAlmostEqual(f["hike_rising"], b[0] + b[1], places=6)

    def test_all_scope_recovers_direct_shift(self):
        d = B1.build(monthly(np.random.default_rng(8)))
        d["y6"] += 4 * d.H * d.R - 1.5 * d.H + 2 * d.H * d.P
        f = B1.fit(d, 6, 0, 0)
        self.assertAlmostEqual(f["theta"], 4, delta=2.5)
        self.assertAlmostEqual(f["hike_rising"] - f["hike_steady"], f["theta"], places=6)

    def test_block1_recovers_effect_and_size(self):
        f = [B1.fit(B1.build(monthly(np.random.default_rng(10 + s), 6.0)), 6, 0, 0, "pressure")["theta"] for s in range(12)]
        self.assertAlmostEqual(np.mean(f), 6, delta=1.6)
        p = [B1.fit(B1.build(monthly(np.random.default_rng(50 + s))), 6, 499, s)["p"] for s in range(60)]
        self.assertLess(np.mean(np.array(p) <= .1), .22)

    def test_block2_detects_jump_and_baseline(self):
        rng = np.random.default_rng(3)
        ix = pd.bdate_range("2009-01-02", "2026-12-21")
        c = ["IDR", *Z.S4B.DON]
        X = pd.DataFrame((rng.normal(size=(len(ix), 1)) * .3 + rng.normal(size=(len(ix), len(c))) * .15).cumsum(0), index=ix, columns=c)
        X.loc["2026-01-28":, "IDR"] += 2
        old = B2.B["placebo_time"]["step_days"]
        B2.B["placebo_time"]["step_days"] = 15
        try:
            pl = B2.placebos(X.to_numpy(), ix)
        finally:
            B2.B["placebo_time"]["step_days"] = old
        E = B2.effects(X, {k: B2.B["adverse"][k] for k in ("msci_jan", "governor")}, pl).set_index(["event", "h"])
        self.assertAlmostEqual(E.effect["msci_jan", 1], 2, delta=.5)
        self.assertLess(abs(E.effect["governor", 1]), .6)
        self.assertEqual(E.base["governor", 1], "2026-07-24")
        self.assertEqual(E.day["governor", 1], "2026-07-27")

    def test_block3_recovers_omitted_driver(self):
        rng = np.random.default_rng(4)
        rows = []
        for i in range(18):
            iso = "IDN" if i == 0 else f"C{i:02d}"
            x = rng.normal(size=(26, 7)).cumsum(0)
            if i == 0:
                x[-3:, 5] -= 8
            y = x[:, 0] * .5 + x[:, 5] * 1.0 + rng.normal(size=26) * .5
            rows.append(pd.DataFrame(x, columns=[*B3.B["base"], "claims_l1", "ge_l1"]).assign(iso=iso, year=range(2000, 2026), reer=y))
        r = B3.compare(pd.concat(rows, ignore_index=True), B3.B["add"], 60, 1)
        self.assertLess(r["gap_base"], -4)
        self.assertLess(abs(r["gap_aug"]), 1.5)
        self.assertLess(r["p"], .1)


if __name__ == "__main__":
    unittest.main()
