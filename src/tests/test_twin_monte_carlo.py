"""DT-04: paired continuation tests with actual nominal MPC solver."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from copy import copy
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from forecasting import STEP, SIGNALS, HistoricalProfile
from forecast_adaptive import AdaptiveForecast
from control_contract import ControlObservation
from digital_twin import TwinState
from mpc_control import MPCController
from twin_rollout import evaluate_policies
from twin_monte_carlo import (ScoreWeights, bernoulli_sequences, evaluate_monte_carlo,
                             evaluate_uncertain_monte_carlo)
from forecast_uncertainty import ResidualLibrary


class MonteCarloTests(unittest.TestCase):
    def setUp(self):
        start=pd.Timestamp('2018-02-01T08:00:00Z')
        issue=start+88*STEP
        history=pd.DataFrame(np.tile([95.,5.],(97,1)),index=pd.date_range(issue-98*STEP,periods=97,freq=STEP),columns=SIGNALS)
        training=history.copy(); training.index=pd.date_range('2017-02-01',periods=97,freq=STEP,tz='UTC')
        model=AdaptiveForecast(HistoricalProfile.fit(training),(.98,.96),(.97,.91))
        self.c=MPCController(start,history.iloc[:0],model); self.c.k=88; self.c.history=history
        self.obs=ControlObservation(88*15.,issue.to_pydatetime(),.6,105.,5.,100.,0.,100.,105.,5.,0.,100.)
        self.profile=pd.DataFrame([[110.,0.],[95.,5.],[40.,50.],[125.,0.],[90.,0.],[80.,0.],[100.,0.],[110.,0.]],
            index=pd.date_range(issue,periods=8,freq=STEP),columns=SIGNALS)

    def evaluate(self, **kw):
        return evaluate_monte_carlo(self.c,self.obs,self.profile,**dict({'n':4,'p':.5,'policy_seed':42},**kw))

    def test_paired_sequences_and_common_virtual_inputs(self):
        r=self.evaluate(); self.assertEqual(len(r.pairs),4)
        for pair in r.pairs:
            self.assertEqual(len(pair.continuation),7)
            for x in (pair.mpc,pair.reactive):
                self.assertEqual(x.intervals[0].transition.before,TwinState(.6,100.))
                np.testing.assert_allclose(x.frame()[list(SIGNALS)],self.profile)
                for name,record in zip(pair.continuation,x.intervals[1:]):
                    self.assertEqual(record.mpc_audit is not None,name=='mpc')
                self.assertAlmostEqual(x.metrics['balance_residual_kwh'],0.)
            self.assertEqual(pair.mpc.first_decision,r.pairs[0].mpc.first_decision)
            self.assertEqual(pair.reactive.first_decision,r.pairs[0].reactive.first_decision)
        self.assertEqual(r.mpc_solves,1+2*sum(s=='mpc' for q in r.pairs for s in q.continuation))

    def test_no_mutation_and_matches_pure_policies(self):
        h=self.c.history.copy(deep=True); original=evaluate_policies(self.c,self.obs,self.profile)
        for p,label in [(0.,'reactive'),(1.,'mpc')]:
            result=self.evaluate(p=p,n=2)
            pure=getattr(original,label)
            for pair in result.pairs:
                np.testing.assert_allclose(getattr(pair,label).frame().bess_kw,pure.frame().bess_kw,rtol=0,atol=1e-9)
        self.assertEqual(self.c.k,88); pd.testing.assert_frame_equal(self.c.history,h)

    def test_prefix_stable_samples_and_repeatable_metrics(self):
        small=self.evaluate(n=2); large=self.evaluate(n=4)
        for a,b in zip(small.pairs,large.pairs):
            self.assertEqual(a.continuation,b.continuation)
            self.assertEqual(a.mpc.metrics,b.mpc.metrics);self.assertEqual(a.reactive.metrics,b.reactive.metrics)
        np.testing.assert_array_equal(bernoulli_sequences(4,8,.5,42),bernoulli_sequences(8,8,.5,42)[:4])

    def test_causality_and_completed_history_after_reactive(self):
        # Force R,R,M,... to explicitly test resumption after skipped solves.
        bits=np.array([[False,False,True,False,True,False,True]])
        with patch('twin_monte_carlo.bernoulli_sequences',return_value=bits):
            a=self.evaluate(n=1)
            changed=self.profile.copy(); changed.iloc[3:]=[[230.,0.]]*5
            b=evaluate_monte_carlo(self.c,self.obs,changed,n=1)
        for label in ('mpc','reactive'):
            x=getattr(a.pairs[0],label); y=getattr(b.pairs[0],label)
            np.testing.assert_allclose(x.frame().p_ref_kw.iloc[:4],y.frame().p_ref_kw.iloc[:4],atol=1e-9,rtol=0)
            for j in (3,5,7):
                audit=x.intervals[j].mpc_audit
                self.assertEqual(audit['mpc_history_valid'],97)
                self.assertEqual(audit['mpc_history_last_utc'],(x.intervals[j].issue_utc-STEP).isoformat())
                self.assertEqual(audit['mpc_observed_load_avg_kw'],self.profile.load_kw.iloc[j-1])
                self.assertEqual(audit['mpc_observed_pv_avg_kw'],self.profile.pv_kw.iloc[j-1])
            self.assertNotEqual(x.intervals[5].mpc_audit['mpc_forecast_load_kw'],y.intervals[5].mpc_audit['mpc_forecast_load_kw'])

    def test_equal_initial_actions_at_midnight(self):
        c=MPCController(self.c.start,self.c.history.iloc[:0],self.c.forecaster)
        profile=self.profile.copy(); profile.index=pd.date_range(c.start,periods=len(profile),freq=STEP)
        r=evaluate_monte_carlo(c,None,profile,n=2,initial_state=TwinState(.6,0.))
        for pair in r.pairs:
            self.assertEqual(pair.mpc.first_decision.p_ref_kw,0.)
            self.assertEqual(pair.reactive.first_decision.p_ref_kw,0.)
            self.assertEqual(pair.mpc.metrics,pair.reactive.metrics)
        self.assertTrue((r.paired_differences().iloc[:,1:]==0).all().all())
        self.assertEqual(c.k,0)

    def test_one_interval_and_one_sample(self):
        r=evaluate_monte_carlo(self.c,self.obs,self.profile.iloc[:1],n=1)
        self.assertEqual(r.pairs[0].continuation,()); self.assertEqual(r.mpc_solves,1)
        self.assertTrue(r.sequences_frame().empty)
        self.assertTrue(r.summary().paired_se.isna().all())
        self.assertEqual(len(r.trajectories_frame()),2)

    def test_score_and_paired_statistics(self):
        weights=ScoreWeights(1.,2.,3.,4.)
        r=self.evaluate(weights=weights)
        f=r.metrics_frame(); d=r.paired_differences(); s=r.summary().set_index('metric')
        expected=f.peak_kw/80+2*f.exceedance_kwh/(80*f.duration_h)+3*f.throughput_kwh/100+4*f.terminal_deficit_kwh/100
        np.testing.assert_allclose(f.score,expected)
        x=d.score_mpc_minus_reactive
        self.assertAlmostEqual(s.loc['score','mean_difference'],x.mean())
        self.assertAlmostEqual(s.loc['score','paired_se'],x.std(ddof=1)/np.sqrt(len(x)))
        self.assertEqual(len(r.trajectories_frame()),64)

    def test_one_shared_chronological_scenario(self):
        start=self.c.start; issues=pd.DatetimeIndex([start-2*pd.Timedelta(days=1),start-pd.Timedelta(days=1),start])
        nominal=np.tile([100.,0.],(3,96,1)); errors=np.zeros_like(nominal); errors[:,:,0]=[[1.],[2.],[1000.]]
        fb=np.zeros((3,96),bool)
        report=dict(method='daily_adaptive',error_sign='actual_minus_forecast',calibration_year=2018,holdout_year=2019,fit_years=[2015,2016,2017],timezone='America/Los_Angeles',signals=list(SIGNALS),horizon_intervals=96,interval_minutes=15,residual_library_saved=True,lambdas={'load_kw':.97,'pv_kw':.91},n_complete_windows=3,fallback_points=0,first_issue_utc=issues[0].isoformat(),last_issue_utc=issues[-1].isoformat())
        lib=ResidualLibrary(issues,nominal,errors,fb,report)
        with patch.object(lib,'generate_development',wraps=lib.generate_development) as gen:
            a=evaluate_uncertain_monte_carlo(self.c,self.obs,lib,scenario_seed=42,n=2,policy_seed=7)
            self.assertEqual(gen.call_count,1)
        self.assertLessEqual(pd.Timestamp(a.virtual.metadata['donor_window_end_utc']),start)
        for q in a.evaluation.pairs:
            for r in (q.mpc,q.reactive):
                np.testing.assert_allclose(r.frame()[list(SIGNALS)],a.virtual.frame[list(SIGNALS)])

    def test_invalid_configuration(self):
        for kw in ({'n':0},{'n':True},{'p':-1.},{'p':float('nan')},{'policy_seed':-1}):
            with self.assertRaises(ValueError): self.evaluate(**kw)
        with self.assertRaises(ValueError): ScoreWeights(0,0,0,0)
        with self.assertRaises(ValueError): ScoreWeights(-1,0,0,0)
        with self.assertRaises(ValueError): evaluate_monte_carlo(self.c,self.obs,self.profile.iloc[[0,2]],n=1)
        with self.assertRaises(ValueError): evaluate_monte_carlo(self.c,None,self.profile,n=1)

if __name__=='__main__': unittest.main()
