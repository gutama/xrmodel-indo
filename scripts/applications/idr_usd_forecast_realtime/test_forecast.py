"""Offline regression tests. Run python -I test_forecast.py from this directory."""
import json
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import block_a_point as A
import block_b_density as B
import block_c_clocks as clocks
import block_e_register as E
import common as C
import fed_shocks as fed


class ForecastTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1213)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.tmp = Path(temp.name)

    def test_recursive_vintages(self):
        times = pd.date_range("2019-01-01", periods=50, tz="UTC")
        x = pd.DataFrame(self.rng.normal(size=(50, 6)), index=times, columns=fed.RATES + ["SP500"])
        first = fed.recursive(x, times[39] + fed.DELAY)
        x.iloc[40:] *= 100
        full = fed.recursive(x, times[-1] + fed.DELAY)
        pd.testing.assert_frame_equal(first, full.iloc[:len(first)])
        np.testing.assert_array_equal(first.iloc[-1, 1:].to_numpy(float), fed.decompose(x.iloc[:40])[-1])
        self.assertEqual(len(first), 11)

    def test_march_origin(self):
        t = pd.Timestamp("2020-03-03 10:00", tz="America/New_York").tz_convert("UTC")
        origin = C.origin_times("ecb", ["2020-03-03"])[0]
        self.assertEqual(t, origin)
        a = C.asof(pd.Series([1.]), pd.DatetimeIndex([t + fed.DELAY]),
                   pd.DatetimeIndex([origin, t + fed.DELAY]))
        self.assertTrue(np.isnan(a[0]))
        self.assertEqual(a[1], 1.)

    def test_jisdor(self):
        d = pd.to_datetime(["2021-04-01", "2021-04-05", "2026-04-01"])
        self.assertEqual(list(C.origin_times("jisdor", d).tz_convert("Asia/Jakarta").strftime("%H:%M")),
                         ["10:15", "16:30", "15:30"])
        self.assertEqual(list(C.jisdor_fixings(d).tz_convert("Asia/Jakarta").strftime("%H:%M")),
                         ["09:45", "16:00", "15:00"])
        self.assertEqual(clocks.subperiods()["dndf_extended"][0], "2021-04-05")

    def test_chronology(self):
        d = pd.bdate_range("2020-01-01", periods=155)
        j = pd.Series(np.exp(self.rng.normal(size=len(d))), index=d)
        e = (j ** 0.9).to_frame("IDR").drop(pd.Timestamp("2020-03-26"))
        times = [pd.Timestamp("2020-03-19 13:00Z"), pd.Timestamp("2020-03-25 18:00Z")]
        times += list(d[5:45:3].tz_localize("UTC") + pd.Timedelta(hours=19))
        ev = pd.DataFrame({"datetime_et": times, "utc": times,
                           "jk_mp_median": self.rng.normal(size=len(times)),
                           "jk_cbi_median": self.rng.normal(size=len(times))})
        with patch.object(C, "load_ecb", return_value=e), patch.object(C, "load_jisdor", return_value=j), \
                patch.object(C, "load_fomc", return_value=ev):
            events, fit = clocks.fomc()
        self.assertLess(events.et0[0], events.jt0[0])
        self.assertFalse(events.matched0[0])
        self.assertFalse(events.matched0[1])
        self.assertTrue(events.matched0[2:].all())
        self.assertEqual(fit.query("sample=='matched' and fixings_after==0").n.iloc[0], len(times)-2)

    def test_horizon_fallback(self):
        n = 621
        cols = "s bi effr ppp_gap dxy asia vix ust10 brent bi_chg res_chg fed_mp fed_cbi stress trend".split()
        panel = pd.DataFrame(self.rng.normal(size=(n, len(cols))), columns=cols)
        with patch.object(C, "build_panel", return_value=panel), patch.object(A, "START_INDEX", 620):
            table = A.forecast_table("ecb").query("model=='carry_reg'").set_index("h")
        self.assertFalse(table.loc[1, "fallback"])
        self.assertTrue(table.loc[250, "fallback"])

    def test_no_fed(self):
        frame = pd.DataFrame([dict(date=pd.Timestamp("2021-01-01"), t=t, h=1, model=m, actual=1.,
                                   f=110 if m == "fed_reg" else 0.25)
                              for t in range(25) for m in A.MODELS])
        base = pd.DataFrame({"h": 1, "model": A.MODELS, "dm_p_one": 0.8})
        self.assertAlmostEqual(A.no_fed_sensitivity(frame, base, "ecb").iloc[0].rel_mae, 0.75)

    def test_all_intervals(self):
        dates = pd.bdate_range("2018-01-01", periods=760)
        panel = pd.DataFrame({"s": 9 + self.rng.normal(0, .001, len(dates)).cumsum(),
                              "stress": 0, "trend": 0}, index=dates)
        choices = []
        for clock in ["ecb", "jisdor"]:
            frame = pd.DataFrame([(t, dates[t], h, m, i * .0001 * (1 + t % 3), False,
                                   panel.s.iloc[t+h] - panel.s.iloc[t] if t+h < len(dates) else np.nan)
                                  for h in C.H for i, m in enumerate(A.MODELS) for t in range(250, 760)],
                                 columns="t date h model f fallback actual".split())
            frame.to_csv(self.tmp / f"a_forecasts_{clock}.csv.gz", index=False)
            choices.extend(dict(clock=clock, h=h, method=m) for h, m in zip(C.H, B.METHODS+["emp_long"]))
        with patch.object(C, "OUT", self.tmp), patch.object(C, "build_panel", return_value=panel), \
                patch.object(E, "band_choice", return_value=pd.DataFrame(choices)), \
                patch.object(B, "garch_fit", return_value=(.001, .05, .90, 5.)):
            reg, _ = E.build(datetime(2017, 1, 1, tzinfo=timezone.utc))
        self.assertEqual(len(reg), 156)
        self.assertTrue(reg.registered.all())
        self.assertTrue((reg.q025 < reg.q975).all())
        self.assertEqual(reg.query("h==250 and clock=='ecb'").q500.nunique(), 13)

    def test_constant_pit(self):
        origins = pd.bdate_range("2021-01-01", periods=50)
        data = pd.DataFrame([dict(t=t, model="rw", h=1, actual=0., date=date,
                                  method=m, in80=0., in95=0., crps=1., width95=.2,
                                  stress=0., trend=0., pit=.9975)
                             for t, date in enumerate(origins) for m in B.METHODS])
        result, _ = B.evaluate(data, "ecb")
        self.assertTrue(result.berkowitz_p.isna().all())
        self.assertTrue((result.cov95 == 0.).all())

    def test_integrity(self):
        old = E.read_verified(E.REG / "register_2026-12-13.csv")
        self.assertEqual(old.query("registered and role=='shadow'").q025.isna().sum(), 99)
        with patch.object(E, "REG", self.tmp), patch.object(E, "build", return_value=(old, pd.DataFrame())), \
                patch.object(E, "datetime") as dt:
            dt.now.return_value = datetime(2026, 12, 13, 1, tzinfo=timezone.utc)
            path = self.tmp / E.write()["file"]
            with self.assertRaises(FileExistsError):
                E.write()
            dt.now.return_value = datetime(2026, 12, 13, 2, tzinfo=timezone.utc)
            self.assertNotEqual(path.name, E.write()["file"])
            E.read_verified(path)
            path.write_bytes(path.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                E.score(path)

    def test_promotion(self):
        err = np.arange(60) % 2 * 2. - 1.
        scores = pd.DataFrame([dict(clock="ecb", h=1, origin=i, model=m,
                                    log_err=e if m=="rw" else e*(.4+i/1000), in95=float(i<57))
                               for i,e in enumerate(err) for m in ("rw", "uip")])
        path = self.tmp / "reg.csv"
        path.with_suffix(".json").write_text(json.dumps({"created_utc": "2026-12-13"}))
        with patch.object(E, "score", return_value=scores):
            result = E.promotion([path, path]).iloc[0]
            self.assertEqual(result.n, 60)
            self.assertFalse(result.eligible)  # benchmark bias is zero
            scores.loc[scores.model=="rw", "log_err"] += .01
            self.assertTrue(E.promotion([path]).iloc[0].eligible)
            scores.loc[scores.origin==0, "in95"] = None
            self.assertFalse(E.promotion([path]).iloc[0].eligible)


if __name__ == "__main__":
    unittest.main()
