"""DT-08A: source trajectories, oracle references, causality and resume."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from forecasting import STEP,TZ,SIGNALS,HistoricalProfile
from forecast_adaptive import AdaptiveForecast
from forecast_uncertainty import ResidualLibrary
from digital_twin import EnergyTwin,TwinState
from twin_screening import dates_for_day,oracle_fields,error_fields,screen_day,summarize,run
from mpc_screening import prepare_day,simulate_day

DAY='2018-02-01'

class ScreeningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.start,cls.idx=dates_for_day(DAY)
        idx=pd.date_range(cls.start-97*STEP,cls.idx[-1],freq=STEP)
        t=np.arange(len(idx))%96/4
        cls.archive=pd.DataFrame({'load_kw':70+40*np.exp(-((t-16)/3)**2),'pv_kw':20*np.maximum(0,np.sin(np.pi*(t-6)/12))},index=idx)
        train=cls.archive.copy();train.index=pd.date_range('2017-02-01',periods=len(train),freq=STEP,tz='UTC')
        cls.forecaster=AdaptiveForecast(HistoricalProfile.fit(train),(.98,.96),(.97,.91))
        cls.b,cls.o=screen_day(cls.archive,cls.forecaster,DAY,modes=('pv_only',))

    def test_calendar_and_holdout(self):
        for day,n in [('2018-03-11',92),('2018-11-04',100),(DAY,96)]:
            self.assertEqual(len(dates_for_day(day)[1]),n)
        for day in ('2019-01-01','2017-12-31','2018-02-01 12:00'):
            with self.assertRaises(ValueError): dates_for_day(day)

    def test_source_replay_matches_existing_simulator(self):
        prepared=prepare_day(self.archive,DAY,self.forecaster)
        for p in ('mpc','reactive'):
            ref=simulate_day(prepared,p,(96,10.,.1) if p=='mpc' else None)
            b=self.b[self.b.source_policy==p]
            for a,c in [('applied_kw','bess_kw'),('soc_after','soc_after'),('peak_after_kw','peak_after_kw'),('pcc_kw','pcc_kw')]:
                np.testing.assert_allclose(b[a],ref[c],rtol=0,atol=1e-8)
        self.assertEqual(len(self.b),192)
        self.assertTrue(self.b.groupby('source_policy').first().same_action.all())

    def test_skip_identical_actions(self):
        keys=['local_date','boundary','source_policy']; distinct=self.b[~self.b.same_action]
        self.assertGreater(len(distinct),0)
        self.assertEqual(len(self.o),len(distinct))
        self.assertEqual(set(map(tuple,self.o[keys].values)),set(map(tuple,distinct[keys].values)))
        self.assertTrue((self.o.delta_lower_kw<=self.o.delta_upper_kw).all())
        self.assertTrue((self.o.conservative_regret_kw>=0).all())

    def test_future_change_does_not_change_current_candidates(self):
        changed=self.archive.copy();changed.loc[self.idx[90]:,'load_kw']+=80
        b,_=screen_day(changed,self.forecaster,DAY,modes=('pv_only',))
        cols=['first_mpc_kw','first_reactive_kw','soc_pu','peak_hist_kw']
        for p in ('mpc','reactive'):
            x=self.b[(self.b.source_policy==p)&(self.b.boundary<=90)]
            y=b[(b.source_policy==p)&(b.boundary<=90)]
            np.testing.assert_allclose(x[cols],y[cols],atol=1e-9,rtol=0)

    def test_regret_and_preference(self):
        f=pd.DataFrame({'load_kw':[130.,60.],'pv_kw':[0.,0.]},index=self.idx[:2])
        for m,r,pref in [(20.,0.,'mpc'),(0.,20.,'reactive')]:
            a=oracle_fields(EnergyTwin(),TwinState(.6,0.),f,m,r,'pv_only')
            self.assertEqual(a['preference'],pref);self.assertAlmostEqual(a['conservative_regret_kw'],20.)
        e=error_fields(pd.DataFrame({'net_kw':[100.,80.]}),f)
        self.assertEqual(e['peak_error_kw'],-30.);self.assertEqual(e['net_mae_kw'],25.)

    def test_chronological_scenarios_shared(self):
        issues=pd.DatetimeIndex([self.start-2*pd.Timedelta(days=1),self.start-pd.Timedelta(days=1),self.start])
        nom=np.tile([100.,0.],(3,96,1));err=np.zeros_like(nom);err[:,:,0]=np.array([1.,2.,1000.])[:,None]
        report=dict(method='daily_adaptive',error_sign='actual_minus_forecast',calibration_year=2018,holdout_year=2019,fit_years=[2015,2016,2017],timezone=TZ,signals=list(SIGNALS),horizon_intervals=96,interval_minutes=15,residual_library_saved=True,lambdas={'load_kw':.97,'pv_kw':.91},n_complete_windows=3,fallback_points=0,first_issue_utc=issues[0].isoformat(),last_issue_utc=issues[-1].isoformat())
        lib=ResidualLibrary(issues,nom,err,np.zeros((3,96),bool),report)
        with patch.object(lib,'generate_development',wraps=lib.generate_development) as spy:
            b,o=screen_day(self.archive,self.forecaster,DAY,library=lib,modes=('pv_only',))
        v=o[o.trajectory=='virtual'];self.assertGreater(len(v),0)
        self.assertEqual(spy.call_count,b[~b.same_action].boundary.nunique())
        self.assertTrue((pd.to_datetime(v.donor_window_end_utc,utc=True)<=self.start).all())
        self.assertTrue((v.groupby('boundary').donor_issue_utc.nunique()==1).all())
        self.assertTrue((b.eligible_donors==2).all())

    def test_summary_and_resume(self):
        c,o,d=summarize(self.b,self.o)
        self.assertEqual(int(c.boundaries.sum()),192)
        self.assertTrue((o.evaluations==o.prefers_mpc+o.prefers_reactive+o.unresolved_or_tie).all())
        self.assertEqual(len(d),2)
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'out'
            with patch('twin_screening.screen_day',return_value=(self.b,self.o)) as spy:
                run(self.archive,self.forecaster,None,[DAY],out,modes=('pv_only',))
                run(self.archive,self.forecaster,None,[DAY],out,modes=('pv_only',),resume=True)
                self.assertEqual(spy.call_count,1)
                with self.assertRaises(ValueError):run(self.archive,self.forecaster,None,[DAY],out,modes=('grid_relaxed',),resume=True)
            self.assertTrue((out/'days'/DAY/'complete.json').exists())

if __name__=='__main__':unittest.main()
