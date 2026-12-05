import csv
from datetime import datetime, timezone
from pathlib import Path
import sys
import unittest

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
from bess_model import BessModel
from control_contract import ControlObservation
from digital_twin import EnergyTwin, TwinState


class EnergyTwinTests(unittest.TestCase):
    def setUp(self):
        self.twin = EnergyTwin()
        self.state = TwinState(.6, 0.)

    def test_balance_and_signs(self):
        for p in (-20., 0., 20.):
            r = self.twin.step(self.state, p, 90., 20.)
            self.assertAlmostEqual(r.pcc_kw, 70-p)
            self.assertAlmostEqual(r.loss_kw, BessModel().loss_kw(p))
            self.assertAlmostEqual(r.stored_delta_kwh, -.25*(p+r.loss_kw))
            self.assertAlmostEqual(r.after.soc_pu, BessModel().predict_soc(.6, p))
            self.assertEqual(r.before, self.state)

    def test_peak_memory_and_export(self):
        s = TwinState(.6, 110.)
        r = self.twin.step(s, 0., 20., 50.)
        self.assertEqual(r.pcc_kw, -30.)
        self.assertEqual(r.after.peak_kw, 110.)
        r2 = self.twin.step(r.after, 0., 120., 0.)
        self.assertEqual(r2.after.peak_kw, 120.)
        self.assertEqual(self.twin.step(self.state, 0., 20., 50.).after.peak_kw, 0.)

    def test_synchronization_and_independent_branches(self):
        obs = ControlObservation(45., datetime(2018, 2, 1, 8, 45, tzinfo=timezone.utc),
                                 .42, 80., 5., 65., 10., 65., 80., 5., 10., 95.)
        s = self.twin.synchronize(obs)
        a = self.twin.step(s, 0., 90., 0.)
        b = self.twin.step(s, 10., 90., 0.)
        self.assertEqual(s, TwinState(.42, 95.))
        self.assertEqual(a.before, b.before)
        self.assertGreater(a.after.soc_pu, b.after.soc_pu)
        boundary = b.observation(60., datetime(2018, 2, 1, 9, tzinfo=timezone.utc))
        self.assertEqual(self.twin.synchronize(boundary), b.after)
        self.assertEqual(boundary.net_kw, 90.)
        self.assertEqual(boundary.p_bess_avg_kw, 10.)

    def test_limits_and_roundoff(self):
        for s in (.2, .20097, .201, .202, .6, .898, .899, .8991, .9):
            state = TwinState(s, 0.)
            lo, hi = self.twin.model.power_bounds(s)
            for p in (lo, hi):
                r = self.twin.step(state, p, 50., 0.)
                self.assertGreaterEqual(r.after.soc_pu, min(s, .201)-1e-12)
                self.assertLessEqual(r.after.soc_pu, max(s, .899)+1e-12)
        r = self.twin.step(self.state, 50.+1e-7, 60., 0.)
        self.assertEqual(r.bess_kw, 50.)
        self.assertGreater(r.reference_correction_kw, 0.)
        for s, p in ((.201, 1.), (.899, -1.), (.6, 51.)):
            with self.assertRaises(ValueError):
                self.twin.step(TwinState(s, 0.), p, 60., 0.)

    def test_metrics_and_terminal_deficit(self):
        a = self.twin.step(TwinState(.6, 120.), 20., 120., 0.)
        b = self.twin.step(a.after, -10., 10., 40.)
        m = self.twin.metrics([a, b])
        self.assertEqual(m['peak_kw'], 120.)
        self.assertEqual(m['future_peak_kw'], 100.)
        self.assertEqual(m['exceedance_kwh'], 5.)
        self.assertEqual(m['throughput_kwh'], 7.5)
        self.assertEqual(m['import_kwh'], 25.)
        self.assertEqual(m['export_kwh'], 5.)
        self.assertEqual(m['grid_charge_kwh'], 0.)
        self.assertAlmostEqual(m['terminal_deficit_kwh'], 2.5+m['loss_kwh'])
        self.assertAlmostEqual(m['balance_residual_kwh'], 0.)
        with self.assertRaises(ValueError):
            self.twin.metrics([b, a])
        with self.assertRaises(ValueError):
            self.twin.metrics([])

    def test_invalid_inputs_and_signed_measured_pv(self):
        for s in (TwinState(.19, 0.), TwinState(.6, -1.), TwinState(.6, float('nan'))):
            with self.assertRaises(ValueError):
                self.twin.step(s, 0., 10., 0.)
        for p, l, pv in ((float('inf'), 10., 0.), (0., -1., 0.), (0., 10., float('nan'))):
            with self.assertRaises(ValueError):
                self.twin.step(self.state, p, l, pv)
        self.assertAlmostEqual(self.twin.step(self.state, 0., 50., -.001).pcc_kw, 50.001)

    def test_replay_annual_reference_trajectories(self):
        path = SRC.parent / 'results/mpc/screening_annual/example_trajectories.csv'
        groups = {}
        with path.open(newline='', encoding='utf-8-sig') as f:
            for row in csv.DictReader(f):
                groups.setdefault((row['local_date'], row['configuration']), []).append(row)
        self.assertEqual(len(groups), 16)
        for key, rows in groups.items():
            self.assertEqual(len(rows), 96, key)
            s = TwinState(.6, 0.)
            steps = []
            for k, row in enumerate(rows):
                self.assertEqual(int(row['step']), k, key)
                self.assertAlmostEqual(s.soc_pu, float(row['soc_before']), places=9)
                r = self.twin.step(s, float(row['bess_kw']), float(row['load_kw']), float(row['pv_kw']))
                for actual, column in ((r.pcc_kw, 'pcc_kw'), (r.loss_kw, 'loss_kw'),
                                       (r.after.soc_pu, 'soc_after'), (r.after.peak_kw, 'peak_after_kw')):
                    self.assertAlmostEqual(actual, float(row[column]), places=8, msg=str(key))
                s = r.after
                steps.append(r)
            self.assertAlmostEqual(self.twin.metrics(steps)['balance_residual_kwh'], 0.)


if __name__ == '__main__':
    unittest.main()
