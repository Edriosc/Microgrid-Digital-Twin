"""Calibrated reactive policy tests, no PLECS or runner dependencies."""
import sys
from pathlib import Path
import unittest
from dataclasses import replace
from datetime import datetime, timezone

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bess_model import BessModel
from control_contract import ControlObservation
from reactive_control import ReactiveConfig, decide

CFG = ReactiveConfig(35., 'pv_only', None, None, energy_model='quadratic')
MODEL = BessModel()


def observation(net, soc=.6, previous=0.):
    return ControlObservation(15., datetime(2018,1,15,8,15,tzinfo=timezone.utc),
        soc, max(net,0.), max(-net,0.), net-previous, previous,
        net-previous, max(net,0.), max(-net,0.), previous, max(0.,net-previous))


class QuadraticReactiveTests(unittest.TestCase):
    def test_initial_and_normal_action(self):
        self.assertEqual(decide(None, CFG).p_ref_kw, 0.)
        self.assertEqual(decide(observation(45., previous=9.), CFG).p_ref_kw, 10.)
        self.assertEqual(decide(observation(45.), CFG).p_ref_kw, 10.)
        self.assertEqual(decide(observation(120.), CFG).p_ref_kw, 50.)

    def test_charge_modes(self):
        self.assertEqual(decide(observation(20.), CFG).p_ref_kw, 0.)
        self.assertEqual(decide(observation(-8.), CFG).p_ref_kw, -8.)
        grid = replace(CFG, charge_mode='grid_headroom')
        self.assertEqual(decide(observation(20.), grid).p_ref_kw, -15.)
        self.assertEqual(decide(observation(-80.), grid).p_ref_kw, -50.)

    def test_energy_bounds(self):
        for s in (.201, .202, .21, .6, .89, .898, .899):
            for net in (-80., 120.):
                p = decide(observation(net,s),CFG).p_ref_kw
                self.assertAlmostEqual(p, MODEL.limit_reference(net if net<0 else net-35.,s))
                nxt = MODEL.predict_soc(s,p)
                self.assertGreaterEqual(nxt, MODEL.soc_min-1e-12)
                self.assertLessEqual(nxt, MODEL.soc_max+1e-12)

    def test_operational_margin_recovery(self):
        self.assertEqual(decide(observation(120.,.20099758), CFG).p_ref_kw,0.)
        self.assertLess(decide(observation(-80.,.20099758), CFG).p_ref_kw,0.)
        self.assertEqual(decide(observation(-80.,.89900001), CFG).p_ref_kw,0.)
        self.assertGreater(decide(observation(120.,.89900001), CFG).p_ref_kw,0.)

    def test_invalid_parameters(self):
        for kwargs in ({'eta_charge':.95}, {'eta_discharge':.95}, {'energy_model':'other'},
                       {'capacity_kwh':200.}, {'power_kw':30.}, {'soc_min':.21}):
            with self.assertRaises(ValueError):
                replace(CFG, **kwargs)
        with self.assertRaises(ValueError):
            decide(observation(120.,.19),CFG)

    def test_legacy_unchanged(self):
        old=ReactiveConfig(35.,'pv_only',.95,.95)
        self.assertAlmostEqual(decide(observation(70.,.21),old).p_ref_kw,3.8)
        self.assertAlmostEqual(decide(observation(-30.,.89),old).p_ref_kw,-1/(.95*.25))
        self.assertEqual(old.energy_model,'constant_efficiency')

if __name__ == '__main__':
    unittest.main()
