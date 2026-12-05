"""DT-02 tests: actual policies and nominal optimizer, no RPC or 2019 data."""
from pathlib import Path
import sys
import unittest
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from forecasting import STEP, SIGNALS, HistoricalProfile
from forecast_adaptive import AdaptiveForecast
from control_contract import ControlObservation
from digital_twin import TwinState
from mpc_control import MPCController
from twin_rollout import evaluate_policies
from reactive_control import decide
from twin_rollout import REACTIVE


class TwinRolloutTests(unittest.TestCase):
    def setUp(self):
        self.start = pd.Timestamp('2018-02-01T08:00:00Z')
        history = pd.DataFrame(np.tile([95., 5.], (97, 1)),
            index=pd.date_range(self.start-97*STEP, periods=97, freq=STEP),
            columns=SIGNALS)
        training = history.copy()
        training.index = pd.date_range('2017-02-01', periods=97, freq=STEP, tz='UTC')
        model = AdaptiveForecast(HistoricalProfile.fit(training), (.98,.96), (.97,.91))
        self.c = MPCController(self.start, history, model)
        self.c.decide(None)
        self.obs = ControlObservation(15., (self.start+STEP).to_pydatetime(),
            .6, 100., 5., 95., 0., 95., 100., 5., 0., 95.)
        self.trajectory = self.profile([[110., 5.], [90., 10.], [40., 50.], [120., 0.]])

    def profile(self, values, issue=None):
        if issue is None:
            issue = self.c.start+self.c.k*STEP
        return pd.DataFrame(values, index=pd.date_range(issue, periods=len(values), freq=STEP), columns=SIGNALS)

    def test_first_actions_match_live_controllers_and_no_mutation(self):
        old_history = self.c.history.copy(deep=True)
        result = evaluate_policies(self.c, self.obs, self.trajectory)
        self.assertEqual(self.c.k, 1)
        pd.testing.assert_frame_equal(self.c.history, old_history)
        self.assertEqual(result.reactive.first_decision, decide(self.obs, REACTIVE))
        action, audit = self.c.decide(self.obs)
        self.assertAlmostEqual(result.mpc.first_decision.p_ref_kw, action.p_ref_kw, places=9)
        self.assertEqual(result.mpc.intervals[0].mpc_audit['mpc_history_last_utc'], audit['mpc_history_last_utc'])

    def test_shared_initial_state_and_virtual_powers(self):
        r = evaluate_policies(self.c, self.obs, self.trajectory)
        for policy in (r.reactive, r.mpc):
            self.assertEqual(policy.intervals[0].transition.before, TwinState(.6, 95.))
            np.testing.assert_allclose(policy.frame()[list(SIGNALS)], self.trajectory)
            self.assertEqual(policy.metrics['intervals'], 4)
            self.assertGreaterEqual(policy.metrics['peak_kw'], 95.)
            self.assertAlmostEqual(policy.metrics['balance_residual_kwh'], 0.)
        self.assertNotEqual(r.reactive.frame().bess_kw.tolist(), r.mpc.frame().bess_kw.tolist())

    def test_causal_prefix_invariance(self):
        # Alter only an unobserved suffix. Decisions up to and including the
        # first changed interval must remain exactly the same (within roundoff).
        altered = self.trajectory.copy()
        altered.iloc[2:] = [[220., 0.], [10., 55.]]
        a = evaluate_policies(self.c, self.obs, self.trajectory)
        b = evaluate_policies(self.c, self.obs, altered)
        for x,y in ((a.reactive,b.reactive),(a.mpc,b.mpc)):
            np.testing.assert_allclose(x.frame().p_ref_kw.iloc[:3], y.frame().p_ref_kw.iloc[:3], atol=1e-9, rtol=0)
            np.testing.assert_allclose(x.frame().soc_after.iloc[:2], y.frame().soc_after.iloc[:2], atol=1e-12, rtol=0)
        self.assertNotEqual(a.reactive.frame().p_ref_kw.iloc[3], b.reactive.frame().p_ref_kw.iloc[3])
        self.assertNotEqual(a.mpc.intervals[3].mpc_audit['mpc_forecast_load_kw'], b.mpc.intervals[3].mpc_audit['mpc_forecast_load_kw'])

    def test_mpc_consumes_only_completed_virtual_means(self):
        r = evaluate_policies(self.c, self.obs, self.trajectory).mpc
        for j, record in enumerate(r.intervals):
            a = record.mpc_audit
            self.assertEqual(a['mpc_history_last_utc'], (record.issue_utc-STEP).isoformat())
            expected = self.obs.p_load_avg_kw if j == 0 else self.trajectory.load_kw.iloc[j-1]
            self.assertEqual(a['mpc_observed_load_avg_kw'], expected)
        self.assertEqual(r.intervals[0].mpc_audit['mpc_horizon'], 95)
        self.assertEqual(r.intervals[-1].mpc_audit['mpc_horizon'], 92)

    def test_repeatable_without_advancing_live_controller(self):
        a = evaluate_policies(self.c, self.obs, self.trajectory)
        b = evaluate_policies(self.c, self.obs, self.trajectory)
        for x,y in ((a.reactive,b.reactive),(a.mpc,b.mpc)):
            np.testing.assert_allclose(x.frame().bess_kw, y.frame().bess_kw, rtol=0, atol=1e-9)
            self.assertEqual(x.metrics,y.metrics)
        self.assertEqual(self.c.k,1)

    def test_initial_zero_boundary(self):
        self.c = MPCController(self.start, self.c.history, self.c.forecaster)
        profile = self.profile([[100.,0.],[110.,0.]])
        r = evaluate_policies(self.c, None, profile, initial_state=TwinState(.6,0.))
        self.assertEqual(r.reactive.first_decision.p_ref_kw,0.)
        self.assertEqual(r.mpc.first_decision.p_ref_kw,0.)
        self.assertEqual(self.c.k,0)
        self.assertEqual(r.mpc.intervals[1].mpc_audit['mpc_observed_load_avg_kw'],100.)

    def test_full_synthetic_day(self):
        self.c = MPCController(self.start, self.c.history, self.c.forecaster)
        t = np.arange(96)/4
        profile = self.profile(np.column_stack((75+30*np.exp(-((t-16)/4)**2),
            50*np.maximum(0, np.sin(np.pi*(t-6)/12)))))
        r = evaluate_policies(self.c, None, profile, initial_state=TwinState(.6,0.))
        for policy in (r.reactive, r.mpc):
            self.assertEqual(policy.metrics['intervals'],96)
            self.assertEqual(policy.metrics['duration_h'],24.)
            self.assertAlmostEqual(policy.metrics['balance_residual_kwh'],0.)
            self.assertGreaterEqual(policy.metrics['soc_min_pu'],.201-1e-12)
            self.assertLessEqual(policy.metrics['soc_max_pu'],.899+1e-12)
            self.assertEqual(policy.intervals[-1].issue_utc+STEP,self.c.end)
        self.assertEqual(r.mpc.intervals[-1].mpc_audit['mpc_horizon'],1)
        self.assertEqual(self.c.k,0)

    def test_invalid_inputs(self):
        bad = self.trajectory.copy(); bad.index += STEP
        for profile in (bad, self.trajectory.iloc[[0,2]], self.trajectory.iloc[:0],
                        self.profile([[-1.,0.]]), self.profile([[float('nan'),0.]]),
                        self.profile([[90.,0.]]*96)):
            with self.assertRaises(ValueError):
                evaluate_policies(self.c, self.obs, profile)
        with self.assertRaises(ValueError):
            evaluate_policies(self.c, None, self.trajectory)
        with self.assertRaises(ValueError):
            evaluate_policies(self.c, self.obs, self.trajectory, initial_state=TwinState(.6,0.))
        self.assertEqual(self.c.k,1)


if __name__ == '__main__':
    unittest.main()
