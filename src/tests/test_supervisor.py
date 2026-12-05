"""SUP-01 tests: actual MPC, predictor, residual library and EnergyTwin."""
from pathlib import Path
from copy import copy
import sys
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from control_contract import ControlObservation
from digital_twin import TwinState
from forecasting import STEP, SIGNALS, HistoricalProfile
from forecast_adaptive import AdaptiveForecast
from forecast_uncertainty import ResidualLibrary
from mpc_control import MPCController
from supervisor import Supervisor, select_expected_peak, _evaluate_pair
from twin_monte_carlo import evaluate_monte_carlo
from twin_uncertainty import nominal_at_boundary


def clone(c):
    x = copy(c)
    x.history = c.history.copy(deep=True)
    return x


def fixture(day='2018-02-01', k=88, load=105., pv=5., soc=.6):
    start = pd.Timestamp(day, tz='America/Los_Angeles').tz_convert('UTC')
    issue = start+k*STEP
    history = pd.DataFrame(np.tile([95., 5.], (97,1)),
        index=pd.date_range(issue-98*STEP, periods=97, freq=STEP), columns=SIGNALS)
    training = history.copy()
    training.index = pd.date_range('2017-02-01', periods=97, freq=STEP, tz='UTC')
    model = AdaptiveForecast(HistoricalProfile.fit(training), (.98,.96), (.97,.91))
    c = MPCController(start, history.iloc[:0], model)
    if k:
        c.k = k
        c.history = history
    obs = ControlObservation(k*15., issue.to_pydatetime(), soc, load, pv,
        load-pv, 0., load-pv, load, pv, 0., max(0.,load-pv)) if k else None
    return c, obs


def library(start, count=2, future=True):
    issues = [start-pd.Timedelta(days=j) for j in range(count,0,-1)]
    if future: issues.append(start)
    idx = pd.DatetimeIndex(issues)
    n = len(idx)
    nominal = np.tile([100.,0.],(n,96,1))
    errors = np.zeros_like(nominal)
    errors[:,:,0] = np.arange(1,n+1)[:,None]*4.
    if future: errors[-1,:,0] = 1000.
    fb = np.zeros((n,96),bool)
    report = dict(method='daily_adaptive', error_sign='actual_minus_forecast',
        calibration_year=2018, holdout_year=2019, fit_years=[2015,2016,2017],
        timezone='America/Los_Angeles', signals=list(SIGNALS), horizon_intervals=96,
        interval_minutes=15, residual_library_saved=True, lambdas={'load_kw':.97,'pv_kw':.91},
        n_complete_windows=n, fallback_points=0, first_issue_utc=idx[0].isoformat(),
        last_issue_utc=idx[-1].isoformat())
    return ResidualLibrary(idx,nominal,errors,fb,report)


class SupervisorTests(unittest.TestCase):
    def setUp(self):
        self.c, self.obs = fixture()
        self.lib = library(self.c.start)

    def test_peak_rule_is_mean_not_vote_and_tie_mpc(self):
        self.assertEqual(select_expected_peak([10,10,100],[11,11,90])[0], 'reactive')
        self.assertEqual(select_expected_peak([10,20],[20,10])[0], 'mpc')
        self.assertEqual(select_expected_peak([10+1e-8],[10])[0], 'mpc')
        self.assertEqual(select_expected_peak([10+1e-6],[10])[0], 'reactive')
        for m,r in [([],[]),([1],[1,2]),([float('nan')],[1]),([-1],[1])]:
            with self.assertRaises(ValueError): select_expected_peak(m,r)

    def test_initial_zero_and_equal_skip_scenarios(self):
        c,obs = fixture(k=0)
        with patch('supervisor.nested_scenarios',side_effect=AssertionError('must skip')):
            result = Supervisor(c,library(c.start)).decide(obs)
            self.assertEqual(result.decision.p_ref_kw,0.)
            self.assertEqual(result.reason,'initial_zero')
            self.assertEqual(c.k,1)
            # SOC at operational lower bound: neither can discharge. Positive
            # nominal net load prevents charging. Both references zero.
            c,obs = fixture(soc=.201)
            result = Supervisor(c,library(c.start)).decide(obs)
            self.assertEqual(result.reason,'equal_references')
            self.assertEqual(result.audit['sup_effective_s'],0)
            self.assertIsNone(result.audit['sup_q_mpc_kw'])
            self.assertEqual(c.k,89)

    def test_pair_parity_with_dt10_primitive(self):
        old = clone(self.c)
        result = Supervisor(self.c,self.lib).decide(self.obs)
        self.assertEqual(result.audit['sup_effective_s'],2)
        self.assertEqual(result.audit['sup_real_mpc_solves'],1)
        self.assertEqual(result.audit['sup_virtual_mpc_solves'],2*2*7)
        self.assertEqual(len(result.scenario_records()),4)
        self.assertEqual(len({s.metadata['donor_index'] for s in result.scenarios}),2)
        self.assertEqual(result.scenarios[0].metadata['seed'],42)
        nominal = nominal_at_boundary(old,self.obs)
        for s in result.scenarios:
            self.assertLessEqual(pd.Timestamp(s.metadata['donor_window_end_utc']),old.start)
            v = self.lib.generate_development(nominal,seed=s.metadata['seed'],episode_start=old.start)
            ref = evaluate_monte_carlo(old,self.obs,v.frame,n=1,p=1.)
            for actual, expected in [(s.mpc,ref.pairs[0].mpc),(s.reactive,ref.pairs[0].reactive)]:
                self.assertEqual(actual.intervals[0].transition.before,TwinState(.6,100.))
                self.assertAlmostEqual(actual.metrics['peak_kw'],expected.metrics['peak_kw'],places=7)
                np.testing.assert_allclose(actual.frame().p_ref_kw,expected.frame().p_ref_kw,atol=1e-7,rtol=0)
                self.assertAlmostEqual(actual.metrics['balance_residual_kwh'],0.,places=7)
                self.assertGreaterEqual(actual.metrics['soc_min_pu'],.201-1e-9)
                self.assertLessEqual(actual.metrics['soc_max_pu'],.899+1e-9)
                for j in range(1,len(actual.intervals)):
                    a = actual.intervals[j].mpc_audit
                    self.assertEqual(a['mpc_observed_load_avg_kw'],v.frame.load_kw.iloc[j-1])
        expected, _ = old.decide(self.obs)
        self.assertEqual(result.mpc_candidate,expected)
        self.assertEqual(self.c.k,old.k)
        pd.testing.assert_frame_equal(self.c.history,old.history)

    def test_repeatability_and_reactive_advances_live_history(self):
        c2 = clone(self.c)
        r1 = Supervisor(self.c,self.lib).decide(self.obs)
        r2 = Supervisor(c2,self.lib).decide(self.obs)
        self.assertEqual(r1.selected,r2.selected)
        self.assertEqual(r1.decision,r2.decision)
        for key in ('sup_q_mpc_kw','sup_q_reactive_kw','sup_delta_kw'):
            self.assertEqual(r1.audit[key],r2.audit[key])
        self.assertEqual([s.metadata for s in r1.scenarios],[s.metadata for s in r2.scenarios])
        c,obs = fixture()
        expected = clone(c); expected.decide(obs)
        # Force the final selection only to test transaction semantics; no
        # claim about the real ranking of this synthetic case.
        with patch('supervisor.select_expected_peak',return_value=('reactive',101.,100.,1.)):
            r = Supervisor(c,library(c.start)).decide(obs)
        self.assertEqual(r.decision.p_ref_kw,r.reactive_candidate.p_ref_kw)
        self.assertEqual(c.k,expected.k)
        pd.testing.assert_frame_equal(c.history,expected.history)
        next_obs = r.scenarios[0].reactive.intervals[0].transition.observation(
            c.k*15.,(c.start+c.k*STEP).to_pydatetime())
        Supervisor(c,library(c.start)).decide(next_obs)
        self.assertEqual(c.k,90)

    def test_missing_donors_fallback_but_errors_propagate(self):
        c,obs = fixture(day='2018-01-01')
        lib = library(c.start,count=0)
        with patch.object(lib,'generate_development',side_effect=AssertionError('future donor')):
            r = Supervisor(c,lib).decide(obs)
        self.assertEqual(r.reason,'fallback_mpc_no_completed_donors')
        self.assertEqual(r.decision.p_ref_kw,r.mpc_candidate.p_ref_kw)
        self.assertEqual(r.audit['sup_effective_s'],0)
        self.assertEqual(c.k,89)
        original = clone(self.c)
        with patch('supervisor._evaluate_pair',side_effect=RuntimeError('solver failure')):
            with self.assertRaisesRegex(RuntimeError,'solver failure'):
                Supervisor(self.c,self.lib).decide(self.obs)
        self.assertEqual(self.c.k,original.k)
        pd.testing.assert_frame_equal(self.c.history,original.history)

    def test_future_change_only_affects_subsequent_virtual_actions(self):
        c = clone(self.c)
        nominal = nominal_at_boundary(c,self.obs)
        v = self.lib.generate_development(nominal,seed=42,episode_start=c.start)
        advanced = clone(c)
        m,audit = advanced.decide(self.obs)
        from twin_rollout import REACTIVE
        from reactive_control import decide
        from forecast_uncertainty import VirtualTrajectory
        r = decide(self.obs,REACTIVE)
        twin = Supervisor(c,self.lib).twin
        state = twin.synchronize(self.obs)
        x = _evaluate_pair(advanced,twin,state,nominal,v,1,m,r,audit)
        altered = v.frame.copy(); altered.loc[altered.index[3:],'load_kw'] += 100.
        y = _evaluate_pair(advanced,twin,state,nominal,VirtualTrajectory(altered,v.metadata),1,m,r,audit)
        for a,b in [(x.mpc,y.mpc),(x.reactive,y.reactive)]:
            np.testing.assert_allclose(a.frame().p_ref_kw.iloc[:4],b.frame().p_ref_kw.iloc[:4],atol=1e-9,rtol=0)
        self.assertEqual(c.k,88)
        self.assertEqual(advanced.k,89)

    def test_bad_observation_and_duplicate_are_rejected(self):
        s = Supervisor(self.c,self.lib)
        with self.assertRaises(ValueError): s.decide(None)
        self.assertEqual(self.c.k,88)
        s.decide(self.obs)
        with self.assertRaises(ValueError): s.decide(self.obs)
        self.assertEqual(self.c.k,89)

    def test_eight_scenario_cap(self):
        c,obs = fixture(k=95)
        # Last interval, no continuation solves, ten eligible donor windows.
        r = Supervisor(c,library(c.start,count=10)).decide(obs)
        self.assertEqual(r.audit['sup_effective_s'],8)
        self.assertEqual(r.audit['sup_virtual_mpc_solves'],0)
        self.assertEqual(len({s.metadata['donor_index'] for s in r.scenarios}),8)


if __name__ == '__main__': unittest.main()
