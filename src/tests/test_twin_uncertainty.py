"""DT-03 synthetic chronological library and actual controller integrations."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from copy import copy
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from forecasting import STEP, TZ, SIGNALS, HistoricalProfile
from forecast_adaptive import AdaptiveForecast
from forecast_uncertainty import ResidualLibrary
from control_contract import ControlObservation
from digital_twin import TwinState
from mpc_control import MPCController
from twin_uncertainty import nominal_at_boundary, evaluate_uncertain_policies, replay_boundary


class TwinUncertaintyTests(unittest.TestCase):
    def setUp(self):
        self.start=pd.Timestamp('2018-02-01',tz=TZ).tz_convert('UTC')
        history=pd.DataFrame(np.tile([95.,5.],(97,1)),index=pd.date_range(self.start-97*STEP,periods=97,freq=STEP),columns=SIGNALS)
        training=history.copy();training.index=pd.date_range('2017-01-01',periods=97,freq=STEP,tz='UTC')
        self.model=AdaptiveForecast(HistoricalProfile.fit(training),(.98,.96),(.97,.91))
        self.c=MPCController(self.start,history,self.model)
        # Boundary 23:00, four intervals left. History contains observations only
        # through 22:30, with the 22:45 observation still to be consumed.
        self.c.k=92
        issue=self.start+92*STEP
        self.c.history=history.reindex(pd.date_range(issue-98*STEP,periods=97,freq=STEP),fill_value=90.)
        self.obs=ControlObservation(92*15.,issue.to_pydatetime(),.6,103.,0.,103.,0.,100.,100.,-.01,0.,105.)
        self.issues=pd.DatetimeIndex([self.start-2*pd.Timedelta(days=1),self.start-pd.Timedelta(days=1),self.start-STEP,self.start,self.start+pd.Timedelta(days=1)])
        self.nom=np.tile([100.,0.],(5,96,1)).astype(float)
        self.err=np.zeros_like(self.nom);self.err[:,:,0]=np.arange(1,6)[:,None]*5;self.err[:,:,1]=np.arange(1,6)[:,None]
        self.fb=np.zeros((5,96),bool)
        self.report=dict(method='daily_adaptive',error_sign='actual_minus_forecast',calibration_year=2018,holdout_year=2019,fit_years=[2015,2016,2017],timezone=TZ,signals=list(SIGNALS),horizon_intervals=96,interval_minutes=15,residual_library_saved=True,lambdas={'load_kw':.97,'pv_kw':.91},n_complete_windows=5,fallback_points=0,first_issue_utc=self.issues[0].isoformat(),last_issue_utc=self.issues[-1].isoformat())
        self.lib=self.library()

    def library(self,errors=None):
        return ResidualLibrary(self.issues,self.nom,self.err if errors is None else errors,self.fb,self.report)

    def test_nominal_matches_mpc_and_no_mutation(self):
        h=self.c.history.copy(deep=True)
        nominal=nominal_at_boundary(self.c,self.obs)
        other=copy(self.c);other.history=h.copy(deep=True)
        action,audit=other.decide(self.obs)
        self.assertEqual(len(nominal),4)
        for s in ('load_kw','pv_kw','net_kw'):
            self.assertAlmostEqual(nominal[s].iloc[0],audit['mpc_forecast_'+s])
        self.assertEqual(self.c.k,92);pd.testing.assert_frame_equal(h,self.c.history)
        self.assertEqual(audit['mpc_pv_floor_kw'],.01)

    def test_only_completed_pre_day_windows_eligible(self):
        f=nominal_at_boundary(self.c,self.obs)
        for seed in range(20):
            r=self.lib.generate_development(f,seed=seed,episode_start=self.start)
            self.assertIn(r.metadata['donor_index'],(0,1))
            self.assertEqual(r.metadata['eligible_donors'],2)
            self.assertLessEqual(pd.Timestamp(r.metadata['donor_window_end_utc']),self.start)
            self.assertEqual(r.metadata['sampling_mode'],'chronological_2018_development')

    def test_future_donor_changes_do_not_change_scenario(self):
        f=nominal_at_boundary(self.c,self.obs)
        e=self.err.copy();e[2:,:,0]+=1000
        a=self.lib.generate_development(f,seed=8,episode_start=self.start)
        b=self.library(e).generate_development(f,seed=8,episode_start=self.start)
        pd.testing.assert_frame_equal(a.frame,b.frame);self.assertEqual(a.metadata,b.metadata)

    def test_default_2019_guard_unchanged(self):
        f=nominal_at_boundary(self.c,self.obs)
        with self.assertRaisesRegex(ValueError,'before 2019'): self.lib.generate(f,seed=1)
        f=f.copy();f.index+=pd.Timedelta(days=365);f['issue_utc']+=pd.Timedelta(days=365)
        self.lib.generate(f,seed=1)
        with self.assertRaises(ValueError):self.lib.generate_development(f,seed=1,episode_start=self.start)

    def test_no_donor_no_fallback_to_future(self):
        start=pd.Timestamp('2018-01-01',tz=TZ).tz_convert('UTC')
        f=nominal_at_boundary(self.c,self.obs).copy();f.index=pd.date_range(start,periods=4,freq=STEP);f['issue_utc']=start
        with self.assertRaisesRegex(ValueError,'No completed'):self.lib.generate_development(f,seed=1,episode_start=start)

    def test_one_scenario_two_rollouts_and_nominal_first_action(self):
        h=self.c.history.copy(deep=True)
        with patch.object(self.lib,'generate_development',wraps=self.lib.generate_development) as spy:
            result=evaluate_uncertain_policies(self.c,self.obs,self.lib,seed=42)
            self.assertEqual(spy.call_count,1)
        a,b=result.rollouts.reactive,result.rollouts.mpc
        for r in (a,b):
            self.assertEqual(r.intervals[0].transition.before,TwinState(.6,105.))
            np.testing.assert_allclose(r.frame()[list(SIGNALS)],result.virtual.frame[list(SIGNALS)])
            self.assertAlmostEqual(r.metrics['balance_residual_kwh'],0.)
        self.assertEqual(self.c.k,92);pd.testing.assert_frame_equal(h,self.c.history)
        action,_=self.c.decide(self.obs)
        self.assertAlmostEqual(action.p_ref_kw,b.first_decision.p_ref_kw,places=9)
        self.assertNotEqual(result.virtual.frame.load_kw.iloc[0],result.nominal.load_kw.iloc[0])
        self.assertEqual(b.intervals[1].mpc_audit['mpc_observed_load_avg_kw'],result.virtual.frame.load_kw.iloc[0])

    def test_seed_does_not_change_first_actions(self):
        a=evaluate_uncertain_policies(self.c,self.obs,self.lib,seed=1)
        b=evaluate_uncertain_policies(self.c,self.obs,self.lib,seed=2)
        for x,y in ((a.rollouts.reactive,b.rollouts.reactive),(a.rollouts.mpc,b.rollouts.mpc)):
            self.assertAlmostEqual(x.first_decision.p_ref_kw,y.first_decision.p_ref_kw,places=9)

    def test_bad_boundary_rejected(self):
        with self.assertRaises(ValueError):nominal_at_boundary(self.c,None)
        with self.assertRaises(ValueError):evaluate_uncertain_policies(self.c,self.obs,self.lib,seed=1,initial_state=TwinState(.6,0.))
        with self.assertRaises(ValueError):evaluate_uncertain_policies(self.c,self.obs,self.lib,seed=-1)

    def test_replay_reads_only_recorded_prefix(self):
        c=MPCController(self.start,self.c.history.iloc[:0],self.model)
        rows=[]
        for j in range(2):
            load=70.+j*10
            rows.append(dict(mpc_issue_utc=(self.start+j*STEP).isoformat(),time_s=(j+1)*15.,
                SOC_pu=.6,P_load_meas_W=load*1000,P_PV_meas_W=0.,P_PCC_meas_W=load*1000,
                P_BESS_W=0.,P_PCC_avg_kW=load,P_load_avg_kW=load,P_PV_avg_kW=0.,
                P_BESS_avg_kW=0.,P_peak_kW=load))
        # Later rows intentionally invalid: must not enter the reconstructed state.
        rows.append(dict(mpc_issue_utc='invalid',time_s=-1.))
        with TemporaryDirectory() as d:
            path=Path(d)/'steps.csv';pd.DataFrame(rows).to_csv(path,index=False)
            obs=replay_boundary(c,path,2)
            self.assertEqual(c.k,2)
            self.assertEqual(c.history.iloc[-1].load_kw,70.)
            self.assertEqual(obs.p_load_avg_kw,80.)
            self.assertEqual(obs.timestamp_utc,(self.start+2*STEP).to_pydatetime())
            self.assertEqual(obs.peak_kw,80.)
            self.assertEqual(len(nominal_at_boundary(c,obs)),94)

    def test_dst_horizon_and_initial_zero(self):
        for day,n in [('2018-03-11',92),('2018-11-04',96)]:
            start=pd.Timestamp(day,tz=TZ).tz_convert('UTC')
            hist=self.c.history.copy();hist.index=pd.date_range(start-97*STEP,periods=97,freq=STEP)
            c=MPCController(start,hist,self.model)
            self.assertEqual(len(nominal_at_boundary(c,None)),n)
        c=MPCController(self.start,self.c.history.iloc[:0],self.model)
        result=evaluate_uncertain_policies(c,None,self.lib,seed=3,initial_state=TwinState(.6,0.))
        self.assertEqual(result.rollouts.mpc.first_decision.p_ref_kw,0.)
        self.assertEqual(result.rollouts.reactive.first_decision.p_ref_kw,0.)
        self.assertEqual(c.k,0)
        self.assertEqual(result.rollouts.mpc.metrics['intervals'],96)


if __name__=='__main__':unittest.main()
