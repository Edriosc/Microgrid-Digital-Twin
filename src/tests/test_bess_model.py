import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bess_model import BessModel


class BessModelTests(unittest.TestCase):
    def setUp(self):
        self.b = BessModel()

    def test_zero(self):
        self.assertEqual(self.b.loss_kw(0), 0)
        self.assertEqual(self.b.predict_soc(.6, 0), .6)

    def test_signs_and_losses(self):
        for p in (5, 20, 40, 50):
            self.assertGreater(self.b.loss_kw(p), 0)
            self.assertEqual(self.b.loss_kw(p), self.b.loss_kw(-p))
            self.assertLess(self.b.delta_energy_kwh(p), -.25*p)
            self.assertTrue(0 < self.b.delta_energy_kwh(-p) < .25*p)

    def test_nominal_power_and_energy_duration(self):
        self.assertEqual(self.b.power_bounds(.6), (-50, 50))
        self.assertAlmostEqual(self.b.delta_energy_kwh(25, .125)*2,
                               self.b.delta_energy_kwh(25))

    def test_bound_inverse_near_limits(self):
        for s in (.201, .202, .22, .32, .6, .78, .88, .898, .899):
            for dt in (.05, .25, .5, 1.):
                lo, hi = self.b.power_bounds(s, dt)
                self.assertTrue(-50 <= lo <= 0 <= hi <= 50)
                self.assertGreaterEqual(self.b.predict_soc(s, hi, dt), .201-1e-12)
                self.assertLessEqual(self.b.predict_soc(s, lo, dt), .899+1e-12)
                if hi < 50:
                    self.assertAlmostEqual(self.b.predict_soc(s, hi, dt), .201)
                if lo > -50:
                    self.assertAlmostEqual(self.b.predict_soc(s, lo, dt), .899)

    def test_recovery_from_operational_margin(self):
        self.assertEqual(self.b.power_bounds(.2009975811160524)[1], 0)
        self.assertEqual(self.b.power_bounds(.8991)[0], 0)
        self.assertLess(self.b.limit_reference(-50, .2009975811160524), 0)
        self.assertGreater(self.b.limit_reference(50, .8991), 0)

    def test_no_hidden_clipping(self):
        self.assertLess(self.b.predict_soc(.202, 50), .201)
        self.assertGreater(self.b.predict_soc(.898, -50), .899)
        self.assertEqual(self.b.limit_reference(100, .6), 50)
        self.assertEqual(self.b.limit_reference(-100, .6), -50)

    def test_lossless_special_case(self):
        m = BessModel(loss_coeff_kw_inv=0)
        self.assertAlmostEqual(m.power_bounds(.211)[1], 4.)
        self.assertAlmostEqual(m.power_bounds(.889)[0], -4.)
        self.assertAlmostEqual(m.delta_energy_kwh(50), -12.5)

    def test_invalid_inputs(self):
        for kw in ({'dt_h':0}, {'capacity_kwh':-1}, {'soc_min':.1},
                   {'loss_coeff_kw_inv':.02}, {'power_max_kw':math.inf}):
            with self.assertRaises(ValueError):
                BessModel(**kw)
        for fn,args in [(self.b.predict_soc,(math.nan,0)),
                        (self.b.loss_kw,(51,)), (self.b.power_bounds,(.19,)),
                        (self.b.limit_reference,(math.inf,.6)),
                        (self.b.delta_energy_kwh,(10,0))]:
            with self.assertRaises(ValueError):
                fn(*args)

    def test_bess03_independent_measured_points(self):
        # Actual measured SOC energy increments supplied by BESS-03 (kWh).
        values = [(-40,9.75852945023945), (-20,4.939253870314186),
                  (-5,1.2460656129567371), (5,-1.2539451652394895),
                  (20,-5.061360993516001), (40,-10.246356799722916)]
        errors = [1000*(self.b.delta_energy_kwh(p)-de) for p,de in values]
        self.assertAlmostEqual(math.sqrt(sum(e*e for e in errors)/6), 1.4242458464354355, places=8)
        self.assertAlmostEqual(max(map(abs,errors)), 2.4777726862872385, places=8)


if __name__ == '__main__':
    unittest.main()
