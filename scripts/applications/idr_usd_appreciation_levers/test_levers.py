"""Offline tests on simulated data. Run: python -I test_levers.py"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

import block_b_measures as B
import block_c_anchor as K
import common as C


class T(unittest.TestCase):
    def setUp(self):
        self.r = np.random.default_rng(5)

    def test_simplex_matches_slsqp(self):
        from scipy.optimize import minimize
        X, y = self.r.normal(size=(60, 5)), self.r.normal(size=60)
        w = C.simplex_ls(X, y, 3.0)
        f = lambda v: (((X - X.mean(0)) @ v - y + y.mean()) ** 2).sum() + 3 * v @ v
        o = minimize(f, np.full(5, .2), bounds=[(0, 1)] * 5, constraints={"type": "eq", "fun": lambda v: v.sum() - 1}, options={"ftol": 1e-14})
        self.assertAlmostEqual(f(w), o.fun, places=5)
        self.assertAlmostEqual(w.sum(), 1)

    def test_sdid_recovers_shift_and_ignores_unit_constants(self):
        f = self.r.normal(size=(140, 1)).cumsum(0)
        Y = f + self.r.normal(size=(140, 8)) * .05 + np.arange(8) * 100
        y = f[:, 0] + 50.0
        y[120:] -= 2
        a = C.sdid(y[:120], Y[:120], y[[121, 139]], Y[[121, 139]])["sdid"]
        b = C.sdid(y[:120] + 9, Y[:120] - 7, y[[121, 139]] + 9, Y[[121, 139]] - 7)["sdid"]
        np.testing.assert_allclose(a, -2, atol=.15)
        np.testing.assert_allclose(a, b, atol=1e-6)

    def test_measure_pipeline(self):
        ix = pd.bdate_range("2009-01-02", "2026-12-21")
        c = ["IDR", *B.DON]
        g = self.r.normal(size=(len(ix), 1)) * .3
        Z = pd.DataFrame((g + self.r.normal(size=(len(ix), len(c))) * .15).cumsum(0), index=ix, columns=c)
        Z.loc["2024-04-24":, "IDR"] -= 3
        old = B.B["placebo_time"]["step_days"]
        B.B["placebo_time"]["step_days"] = 10
        try:
            E = B.run(Z, B.B["measures"], {})["effects"]
        finally:
            B.B["placebo_time"]["step_days"] = old
        m = E[(E.measure == "hike_2024") & (E.h == 1)].iloc[0]
        self.assertAlmostEqual(m.effect, -3, delta=.8)
        self.assertLess(m.p_app, .05)
        self.assertEqual(m.baseline, "2024-04-23")
        s = E[E.measure == "hike_2026a"]
        self.assertEqual(s.h.tolist(), [1, 5])
        self.assertTrue((pd.to_datetime(s.day) < "2026-06-01").all())

    def panel(self):
        rows = []
        for i in range(15):
            x = self.r.normal(size=(26, 5)).cumsum(0) * 3
            u = self.r.normal(size=26)
            for t in range(1, 26):
                u[t] += .4 * u[t - 1]
            y = x @ self.beta + u + i * 10
            rows.append(pd.DataFrame(x, columns=K.XS).assign(reer=y, iso=f"C{i:02d}", year=range(2000, 2026)))
        return pd.concat(rows, ignore_index=True)

    def test_dols_and_pmg(self):
        self.beta = np.array([1.0, .5, .3, -.2, 0])
        d = self.panel()
        b, se, n, _ = K.dols(d)
        np.testing.assert_allclose(b, self.beta, atol=.08)
        self.assertEqual(n, 15 * 23)
        th, _, phi, ok = K.pmg(d, b)
        self.assertTrue(ok)
        np.testing.assert_allclose(th, self.beta, atol=.08)
        self.assertLess(phi.mean(), -.3)

    def test_holm(self):
        np.testing.assert_allclose(C.holm(np.array([.01, .04, .03])), [.03, .06, .06])


if __name__ == "__main__":
    unittest.main()
