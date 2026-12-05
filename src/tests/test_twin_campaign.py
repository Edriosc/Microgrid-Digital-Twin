"""Integration tests with the actual MPC, virtual plant and residual library.
Run on the complete repository (no real data, no PLECS needed).
"""
from pathlib import Path
import sys
import unittest
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from forecasting import STEP,TZ,SIGNALS,HistoricalProfile
from forecast_adaptive import AdaptiveForecast
from forecast_uncertainty import ResidualLibrary
from twin_screening import dates_for_day,screen_day
from twin_campaign import reconstruct,evaluate_state,aggregate,issue_policy_seed
from twin_uncertainty import nominal_at_boundary
from mpc_control import MPCController,HISTORY,TS_SIM
from digital_twin import EnergyTwin,TwinState
from twin_sampling import KEY

class CampaignTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.day='2018-02-01';cls.start,cls.idx=dates_for_day(cls.day)
        idx=pd.date_range(cls.start-HISTORY*STEP,cls.idx[-1],freq=STEP)
        t=np.arange(len(idx))%96/4
        cls.archive=pd.DataFrame({'load_kw':80+40*np.exp(-((t-18)/4)**2),'pv_kw':20*np.maximum(0,np.sin(np.pi*(t-6)/12))},index=idx)
        train=cls.archive.copy();train.index=pd.date_range('2017-02-01',periods=len(train),freq=STEP,tz='UTC')
        cls.model=AdaptiveForecast(HistoricalProfile.fit(train),(.98,.96),(.97,.91))
        issues=pd.DatetimeIndex([cls.start-2*pd.Timedelta(days=1),cls.start-pd.Timedelta(days=1),cls.start])
        nom=np.tile([100.,0.],(3,96,1));err=np.zeros_like(nom);err[:,:,0]=np.array([1.,2.,1000.])[:,None]
        report=dict(method='daily_adaptive',error_sign='actual_minus_forecast',calibration_year=2018,holdout_year=2019,fit_years=[2015,2016,2017],timezone=TZ,signals=list(SIGNALS),horizon_intervals=96,interval_minutes=15,residual_library_saved=True,lambdas={'load_kw':.97,'pv_kw':.91},n_complete_windows=3,fallback_points=0,first_issue_utc=issues[0].isoformat(),last_issue_utc=issues[-1].isoformat())
        cls.lib=ResidualLibrary(issues,nom,err,np.zeros((3,96),bool),report)
        cls.b,cls.o=screen_day(cls.archive,cls.model,cls.day,library=cls.lib)
        chosen=cls.b[(~cls.b.same_action)&(cls.b.horizon>1)].sort_values('boundary').tail(1).assign(sample_id=1)
        cls.row=next(chosen.itertuples(index=False))
        cls.prev=cls.b.set_index(KEY,drop=False).loc[(cls.day,cls.row.boundary-1,cls.row.source_policy)]
        cls.refs=cls.o.set_index(KEY).sort_index().loc[(cls.day,cls.row.boundary,cls.row.source_policy)].set_index(['trajectory','mode'])

    def test_reconstruct_vs_sequential_history(self):
        c,obs=reconstruct(self.archive,self.model,self.row,self.prev)
        hist=self.archive.reindex(pd.date_range(self.start-HISTORY*STEP,periods=HISTORY,freq=STEP))[list(SIGNALS)]
        live=MPCController(self.start,hist,self.model);previous=None;twin=EnergyTwin()
        b=self.b[self.b.source_policy==self.row.source_policy].sort_values('boundary')
        for z in b.iloc[:self.row.boundary].itertuples(index=False):
            live.decide(previous)
            tr=twin.step(TwinState(z.soc_pu,z.peak_hist_kw),z.applied_kw,z.actual_load_kw,z.actual_pv_kw)
            previous=tr.observation((z.boundary+1)*TS_SIM,(pd.Timestamp(z.issue_utc)+STEP).to_pydatetime())
        self.assertEqual(c.k,live.k);pd.testing.assert_frame_equal(c.history,live.history,check_freq=False)
        self.assertEqual(obs,previous)
        pd.testing.assert_frame_equal(nominal_at_boundary(c,obs),nominal_at_boundary(live,previous))

    def test_future_invariance(self):
        changed=self.archive.copy();changed.loc[pd.Timestamp(self.row.issue_utc):,'load_kw']+=1000
        a,x=reconstruct(self.archive,self.model,self.row,self.prev);b,y=reconstruct(changed,self.model,self.row,self.prev)
        pd.testing.assert_frame_equal(a.history,b.history);self.assertEqual(x,y)
        pd.testing.assert_frame_equal(nominal_at_boundary(a,x),nominal_at_boundary(b,y))

    def test_campaign_real_solver_and_oracle(self):
        e,d,m=evaluate_state(self.archive,self.model,self.lib,self.row,self.prev,self.refs,seed=42,n=3,policy_seed=42)
        self.assertEqual(len(e),6);self.assertEqual(len(d),5);self.assertEqual(len(m),10)
        self.assertEqual(e.donor_issue_utc.nunique(),1)
        np.testing.assert_allclose(e.total_error_kw,e.continuation_error_kw+e.scenario_error_kw,atol=1e-12)
        self.assertTrue((e.mc_selection_regret_kw>=0).all())
        self.assertTrue((e[e.p_mpc==.5].n_pairs==3).all())
        self.assertTrue((e[e.p_mpc.isin([0,1])].n_pairs==1).all())
        # Same actual selected state, two seeds must be averaged before weighting.
        sample=pd.DataFrame({'sample_id':[1],'sample_weight':[10.],'local_date':[self.day],'source_policy':[self.row.source_policy]})
        summary=aggregate(e,sample)
        self.assertEqual(len(summary),6)
        np.testing.assert_allclose(summary.sort_values(['p_mpc','mode']).mc_delta_kw,e.sort_values(['p_mpc','mode']).mc_delta_kw)

    def test_issue_stream(self):
        self.assertEqual(issue_policy_seed(42,self.row.issue_utc),issue_policy_seed(42,pd.Timestamp(self.row.issue_utc)))
        self.assertNotEqual(issue_policy_seed(42,self.row.issue_utc),issue_policy_seed(42,pd.Timestamp(self.row.issue_utc)+STEP))

if __name__=='__main__': unittest.main()
