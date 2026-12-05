import sys
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from forecasting import HistoricalProfile, STEP, TZ
from forecast_evaluation import VALIDATION_START
from forecast_adaptive import AdaptiveForecast
from forecast_residuals import trajectories, characterize, stats, corr, restore_model

class ResidualTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        idx=pd.date_range('2017-12-18','2018-01-04',freq=STEP,tz=TZ,inclusive='left').tz_convert('UTC')
        t=np.arange(len(idx)); h=idx.tz_convert(TZ).hour.to_numpy()
        cls.archive=pd.DataFrame({'load_kw':60+0.002*t+10*np.sin(t/18),'pv_kw':np.maximum(0,20*np.sin(np.pi*(h-6)/12))},index=idx)
        cls.model=AdaptiveForecast(HistoricalProfile.fit(cls.archive.loc[cls.archive.index<VALIDATION_START]),(.98,.96),(.97,.91))
        cls.start=VALIDATION_START; cls.end=cls.start+120*STEP

    def test_batch_matches_public_forecast(self):
        o,f,y,b,x=trajectories(self.archive,self.model,self.start,self.end,24)
        self.assertEqual(f.shape,(97,24,2)); self.assertEqual(x,0)
        for i in (0,48,96):
            p=self.model.forecast('daily_adaptive',o[i],self.archive.loc[self.archive.index<o[i]],24)
            np.testing.assert_allclose(f[i],p[['load_kw','pv_kw']])
            np.testing.assert_allclose(y[i],self.archive.reindex(p.index))

    def test_future_changes_error_not_forecast_at_fixed_origin(self):
        o,f,y,_,_=trajectories(self.archive,self.model,self.start,self.end,24)
        changed=self.archive.copy(); changed.loc[self.start:,'load_kw']+=50
        _,f2,y2,_,_=trajectories(changed,self.model,self.start,self.end,24)
        np.testing.assert_array_equal(f[0],f2[0]); np.testing.assert_allclose(y2[0,:,0]-y[0,:,0],50)

    def test_gap_excludes_exact_windows(self):
        a=self.archive.copy();a.loc[self.start+23*STEP]=np.nan
        o,f,y,b,x=trajectories(a,self.model,self.start,self.end,24)
        self.assertEqual(x,24);self.assertEqual(len(o),73)
        self.assertTrue(np.isfinite(y).all())

    def test_error_sign_net_and_peak(self):
        o=pd.date_range(self.start,periods=3,freq=STEP)
        f=np.zeros((3,24,2)); f[:,:,0]=70; f[:,:,1]=5
        y=f+np.array([10.,2.]);a,g,c,t,p=characterize(o,f,y)
        self.assertEqual(a.query('signal=="net_kw"').bias_kw.iloc[0],8)
        self.assertEqual(p.query('condition=="all"').bias_kw.iloc[0],8)
        self.assertEqual(g.query('condition=="forecast_net_ge_80" and group=="True"').n.sum(),0)
        self.assertTrue(c.load_pv_corr.isna().all())

    def test_temporal_correlation_does_not_bridge_gaps(self):
        o=pd.DatetimeIndex([self.start,self.start+STEP,self.start+3*STEP])
        f=np.zeros((3,24,2)); y=f.copy(); y[:,:,0]=np.arange(3)[:,None]
        _,_,_,t,_=characterize(o,f,y)
        self.assertEqual(t.query('kind=="across_issues" and lead==1 and lag_intervals==1 and signal=="load_kw"').n.iloc[0],1)

    def test_restore_parameters_and_holdout(self):
        r=dict(training_years=[2015,2016,2017],validation_year=2018,holdout_year=2019,fit_end_utc=self.start.isoformat(),timezone=TZ,lambdas={'historical_adaptive':{'load_kw':.98,'pv_kw':.96},'daily_adaptive':{'load_kw':.97,'pv_kw':.91}})
        model=restore_model(self.archive,r); self.assertEqual(model.daily_lambda,(.97,.91))
        with self.assertRaises(ValueError): trajectories(self.archive,model,self.start,pd.Timestamp('2019-01-02',tz=TZ))
        r['holdout_year']=2020
        with self.assertRaises(ValueError): restore_model(self.archive,r)

if __name__=='__main__':unittest.main()
