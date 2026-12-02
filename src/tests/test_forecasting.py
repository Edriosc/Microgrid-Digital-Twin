import sys
from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from forecasting import HistoricalProfile, METHODS, STEP, TZ, utc_grid, checked_history
from forecast_evaluation import load_development, evaluate, run, VALIDATION_START


def data(index):
    local=index.tz_convert(TZ)
    h=np.asarray(local.hour+local.minute/60,dtype=float)
    return pd.DataFrame({'load_kw':40+2*h+3*np.asarray(local.dayofweek<5),
                         'pv_kw':np.maximum(0,30*np.sin(np.pi*(h-6)/12))},index=index)


class ForecastTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train=data(pd.date_range('2017-12-18', '2018-01-01',freq=STEP,tz=TZ,inclusive='left').tz_convert('UTC'))
        cls.profile=HistoricalProfile.fit(cls.train)
        cls.issue=VALIDATION_START
        cls.history=cls.train.iloc[-96:]

    def test_horizon_and_index_contract(self):
        for method in METHODS:
            p=self.profile.forecast(method,self.issue,self.history,96)
            self.assertEqual(len(p),96)
            self.assertEqual(p.index[0],self.issue)
            self.assertEqual(p.index[-1],self.issue+95*STEP)
            np.testing.assert_array_equal(p.lead_intervals,np.arange(1,97))
            np.testing.assert_allclose(p.net_kw,p.load_kw-p.pv_kw)
        for h in (0,97,1.5,True):
            with self.assertRaises(ValueError): self.profile.forecast('persistence',self.issue,self.history,h)

    def test_persistence(self):
        p=self.profile.forecast('persistence',self.issue,self.history,4)
        np.testing.assert_allclose(p[['load_kw','pv_kw']],np.tile(self.history.iloc[-1].to_numpy(),(4,1)))
        self.assertFalse(p.used_profile_fallback.any())

    def test_daily_exact_utc_lag(self):
        p=self.profile.forecast('daily_persistence',self.issue,self.history)
        np.testing.assert_allclose(p[['load_kw','pv_kw']],self.history)
        self.assertFalse(p.used_profile_fallback.any())
        for day in ('2018-03-11','2018-11-04'):
            issue=pd.Timestamp(day,tz=TZ).tz_convert('UTC')
            h=data(pd.date_range(issue-96*STEP,periods=96,freq=STEP))
            p=self.profile.forecast('daily_persistence',issue,h)
            np.testing.assert_allclose(p[['load_kw','pv_kw']],h)
            self.assertEqual(p.index[-1]-p.index[0],95*STEP)

    def test_profile_weekday_weekend_and_no_refit(self):
        p=self.profile.forecast('historical_profile',self.issue,self.history)
        np.testing.assert_allclose(p[['load_kw','pv_kw']],self.profile.means[0])
        issue=pd.Timestamp('2018-01-06',tz=TZ).tz_convert('UTC')
        p=self.profile.forecast('historical_profile',issue,self.history)
        np.testing.assert_allclose(p[['load_kw','pv_kw']],self.profile.means[1])
        with self.assertRaises(ValueError): HistoricalProfile.fit(data(pd.date_range(self.issue,periods=96,freq=STEP)))
        with self.assertRaises(ValueError): self.profile.forecast('historical_profile',self.issue-STEP,self.history.iloc[:-1])

    def test_future_rejected_and_batch_invariance(self):
        future=data(pd.date_range(self.issue,periods=96,freq=STEP))
        archive=pd.concat([self.history,future])
        poisoned=archive.copy();poisoned.loc[self.issue:,:]=999999
        targets=pd.date_range(self.issue,periods=96,freq=STEP)
        origins=pd.DatetimeIndex([self.issue]*96)
        for m in METHODS:
            with self.assertRaises(ValueError): self.profile.forecast(m,self.issue,archive)
            a,f=self.profile.predict_at(m,origins,targets,archive)
            b,g=self.profile.predict_at(m,origins,targets,poisoned)
            np.testing.assert_array_equal(a,b);np.testing.assert_array_equal(f,g)
            p=self.profile.forecast(m,self.issue,self.history)
            np.testing.assert_array_equal(a,p[['load_kw','pv_kw']].to_numpy())

    def test_missing_lag_fallback(self):
        h=self.history.copy();h.iloc[-1]=np.nan;h=h.iloc[1:]
        base=self.profile.forecast('historical_profile',self.issue,h)
        p=self.profile.forecast('persistence',self.issue,h)
        self.assertTrue(p.used_profile_fallback.all())
        np.testing.assert_allclose(p[['load_kw','pv_kw']],base[['load_kw','pv_kw']])
        p=self.profile.forecast('daily_persistence',self.issue,h)
        self.assertEqual(p.used_profile_fallback.sum(),2)
        np.testing.assert_allclose(p[['load_kw','pv_kw']].iloc[[0,-1]],base[['load_kw','pv_kw']].iloc[[0,-1]])

    def test_common_scoring_and_holdout(self):
        future=data(pd.date_range(self.issue,periods=100,freq=STEP));future.iloc[5]=np.nan
        archive=pd.concat([self.history,future])
        r=evaluate(archive,self.profile,(1,4,96),self.issue,self.issue+100*STEP)
        self.assertEqual(len(r),27)
        for _,g in r.groupby(['lead_intervals','signal']): self.assertEqual(g.n.nunique(),1)
        self.assertEqual(r[r.lead_intervals==1].n.iloc[0],99)
        with self.assertRaises(ValueError): evaluate(archive,self.profile,(1,),self.issue,pd.Timestamp('2019-01-02',tz=TZ))
        # CSV ingestion must exclude test values (even deliberately invalid ones).
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'clean.csv'
            idx=pd.DatetimeIndex([self.issue-STEP,self.issue,pd.Timestamp('2019-01-01',tz=TZ).tz_convert('UTC')])
            pd.DataFrame({'timestamp_utc':idx,'load_kw':[40,50,-999], 'pv_kw':[0,1,-999], 'valid':[True,True,True], 'split':['train','validation','test']}).to_csv(path,index=False)
            dev=load_development(path)
            self.assertEqual(len(dev),2)
            self.assertEqual(dev.load_kw.tolist(),[40,50])

    def test_invalid_history(self):
        for h in (self.history.iloc[::-1],pd.concat([self.history,self.history.iloc[-1:]]),self.history.tz_localize(None)):
            with self.assertRaises(ValueError): checked_history(h)
        h=self.history.copy();h.iloc[0,0]=-1
        with self.assertRaises(ValueError): checked_history(h)
        with self.assertRaises(ValueError): self.profile.forecast('daily_persistence',self.issue+pd.Timedelta(seconds=1),self.history)

    def test_end_to_end_synthetic(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'clean.csv';out=Path(d)/'out'
            # Full validation year and two weeks of train; no real data used.
            idx=pd.date_range('2017-12-18','2019-01-01',freq=STEP,tz=TZ,inclusive='left').tz_convert('UTC')
            f=data(idx);f['valid']=True;f['split']=np.where(idx.tz_convert(TZ).year==2017,'train','validation');f.index.name='timestamp_utc';f.to_csv(path)
            import contextlib,io,json
            with contextlib.redirect_stdout(io.StringIO()): r=run(path,out)
            self.assertEqual(len(r),54)
            self.assertEqual(r[r.lead_intervals==1].n.iloc[0],35040)
            self.assertEqual(r[r.lead_intervals==96].n.iloc[0],34945)
            self.assertEqual(len(pd.read_csv(out/'example_forecasts.csv')),576)
            self.assertEqual(len(pd.read_csv(out/'historical_profile.csv')),192)
            self.assertEqual(json.loads((out/'forecast_report.json').read_text())['validation_valid'],35040)
            with self.assertRaises(FileExistsError): run(path,out)

if __name__=='__main__': unittest.main()
