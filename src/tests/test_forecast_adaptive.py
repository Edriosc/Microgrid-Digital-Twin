import sys
from pathlib import Path
import unittest
import tempfile, contextlib, io, json
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from forecasting import HistoricalProfile, STEP, TZ, METHODS
from forecast_adaptive import (AdaptiveForecast, ADAPTIVE, ALL_METHODS, fit_adaptive,
                               apply_correction)
from forecast_adaptive_evaluation import evaluate_adaptive, peak_row, run, WINDOWS
from forecast_evaluation import evaluate, VALIDATION_START


def data(idx):
    local=idx.tz_convert(TZ)
    h=np.asarray(local.hour+local.minute/60,dtype=float)
    return pd.DataFrame({'load_kw':50+20*np.sin(h*np.pi/12)**2+5*np.asarray(local.dayofweek<5),
        'pv_kw':np.maximum(0,30*np.sin((h-6)*np.pi/12))},index=idx)


class AdaptiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.issue=VALIDATION_START
        cls.train=data(pd.date_range('2017-12-18','2018-01-01',freq=STEP,tz=TZ,inclusive='left').tz_convert('UTC'))
        cls.profile=HistoricalProfile.fit(cls.train)
        cls.hist=cls.train.iloc[-97:].copy()
        cls.hist.iloc[-1,0]+=10
        cls.model=AdaptiveForecast(cls.profile,(.8,.6),(.9,.7))

    def test_historical_formula(self):
        p=self.model.forecast('historical_adaptive',self.issue,self.hist,48)
        base=self.profile.forecast('historical_profile',self.issue,self.hist,48)
        last=self.hist.index[-1].tz_convert(TZ)
        a=self.profile.means[int(last.dayofweek>=5),last.hour*4+last.minute//15]
        expected=np.maximum(0,base[['load_kw','pv_kw']].to_numpy()+(self.hist.iloc[-1].to_numpy()-a)*np.array([.8,.6])**np.arange(1,49)[:,None])
        np.testing.assert_allclose(p[['load_kw','pv_kw']],expected)
        self.assertFalse(p.used_profile_fallback.any())

    def test_daily_formula_and_97_lag(self):
        p=self.model.forecast('daily_adaptive',self.issue,self.hist,96)
        b=self.hist.iloc[1:].to_numpy()
        d=self.hist.iloc[-1].to_numpy()-self.hist.iloc[0].to_numpy()
        np.testing.assert_allclose(p[['load_kw','pv_kw']],np.maximum(0,b+d*np.array([.9,.7])**np.arange(1,97)[:,None]))
        self.assertFalse(p.used_profile_fallback.any())
        q=self.model.forecast('daily_adaptive',self.issue,self.hist.iloc[1:],96)
        self.assertTrue(q.used_profile_fallback.all())
        np.testing.assert_allclose(q[['load_kw','pv_kw']],b)

    def test_zero_lambda_recovers_baselines(self):
        model=AdaptiveForecast(self.profile,(0.,0.),(0.,0.))
        for a,b in zip(ADAPTIVE,('historical_profile','daily_persistence')):
            np.testing.assert_allclose(model.forecast(a,self.issue,self.hist)[['load_kw','pv_kw']],self.profile.forecast(b,self.issue,self.hist)[['load_kw','pv_kw']])

    def test_future_rejection_and_invariance(self):
        future=data(pd.date_range(self.issue,periods=96,freq=STEP))
        archive=pd.concat([self.hist,future]); poisoned=archive.copy();poisoned.loc[self.issue:]=999999
        for m in ALL_METHODS:
            with self.assertRaises(ValueError): self.model.forecast(m,self.issue,archive)
            orig=pd.DatetimeIndex([self.issue]*96)
            a,f=self.model.predict_at(m,orig,future.index,archive)
            b,g=self.model.predict_at(m,orig,future.index,poisoned)
            np.testing.assert_array_equal(a,b);np.testing.assert_array_equal(f,g)
            np.testing.assert_allclose(a,self.model.forecast(m,self.issue,self.hist)[['load_kw','pv_kw']])

    def test_missing_daily_target_fallback(self):
        h=self.hist.copy(); h.iloc[5]=np.nan
        a=self.model.forecast('daily_adaptive',self.issue,h)
        b=self.profile.forecast('historical_profile',self.issue,h)
        self.assertTrue(a.used_profile_fallback.iloc[4]);self.assertEqual(a.used_profile_fallback.sum(),1)
        np.testing.assert_allclose(a[['load_kw','pv_kw']].iloc[4],b[['load_kw','pv_kw']].iloc[4])

    def test_clipping_and_input_validation(self):
        np.testing.assert_array_equal(apply_correction(np.array([[1.,0.]]),np.array([[-5.,-1.]]),np.array([1]),(1.,1.)),[[0.,0.]])
        for h in (0,97,1.5,True):
            with self.assertRaises(ValueError): self.model.forecast('daily_adaptive',self.issue,self.hist,h)
        with self.assertRaises(ValueError): AdaptiveForecast(self.profile,(-.1,1.),(1.,1.))
        with self.assertRaises(ValueError): self.model.forecast('daily_adaptive',self.issue+pd.Timedelta(seconds=1),self.hist)

    def test_dst_lags(self):
        for day in ('2018-03-11','2018-11-04'):
            issue=pd.Timestamp(day,tz=TZ).tz_convert('UTC')
            h=data(pd.date_range(issue-97*STEP,periods=97,freq=STEP)); h.iloc[-1,0]+=7
            a=self.model.forecast('daily_adaptive',issue,h)
            d=h.iloc[-1].to_numpy()-h.iloc[0].to_numpy()
            np.testing.assert_allclose(a[['load_kw','pv_kw']],np.maximum(0,h.iloc[1:].to_numpy()+d*np.array([.9,.7])**np.arange(1,97)[:,None]))

    def test_peak_metrics(self):
        r=peak_row('x',24,np.array([90.,70.,95.,50.]),np.array([85.,85.,75.,50.]))
        self.assertEqual((r['true_positive'],r['false_positive'],r['false_negative']),(1,1,1))
        self.assertEqual(r['recall'],.5); self.assertEqual(r['precision'],.5)
        self.assertEqual(r['peak_mae_kw'],10.)

    def test_evaluation_common_windows_and_baselines(self):
        actual=data(pd.date_range(self.issue,periods=120,freq=STEP));actual.iloc[10]=np.nan
        archive=pd.concat([self.hist,actual]); end=self.issue+120*STEP
        point,window=evaluate_adaptive(archive,self.model,self.issue,end)
        self.assertEqual(len(point),90);self.assertEqual(len(window),15)
        for _,g in point.groupby(['lead_intervals','signal']):self.assertEqual(g.n.nunique(),1)
        for _,g in window.groupby('horizon_intervals'):self.assertEqual(g.n.nunique(),1)
        self.assertEqual(window[window.horizon_intervals==96].n.iloc[0],14)
        old=evaluate(archive,self.profile,start=self.issue,end=end)
        cols=['method','signal','lead_intervals']; a=point[point.method.isin(METHODS)].sort_values(cols);b=old.sort_values(cols)
        np.testing.assert_allclose(a[['mae_kw','rmse_kw','bias_kw']],b[['mae_kw','rmse_kw','bias_kw']])
        # Brute force comparison of all complete 96-interval windows.
        y=[]; z=[]
        for issue in actual.index[:25]:
            target=actual.loc[issue:].iloc[:96]
            if target.isna().any().any():continue
            h=archive.loc[archive.index<issue]
            y.append((target.load_kw-target.pv_kw).max())
            z.append(self.model.forecast('daily_adaptive',issue,h,96).net_kw.max())
        expected=peak_row('daily_adaptive',96,np.array(y),np.array(z))
        got=window[(window.method=='daily_adaptive')&(window.horizon_intervals==96)].iloc[0]
        self.assertAlmostEqual(got.peak_mae_kw,expected['peak_mae_kw'])
        self.assertAlmostEqual(got.peak_bias_kw,expected['peak_bias_kw'])
        self.assertEqual(got.n,len(y))

    def test_calibration_folds_and_holdout(self):
        # Short, synthetic yearly blocks; no real data used.
        idx=pd.DatetimeIndex([] ,tz='UTC')
        for y in (2015,2016,2017):
            idx=idx.append(pd.date_range(f'{y}-01-01',periods=7*96,freq=STEP,tz=TZ).tz_convert('UTC'))
        train=data(idx); model,table=fit_adaptive(train)
        self.assertEqual(len(table),404);self.assertEqual(table.selected.sum(),4)
        for _,g in table.groupby(['method','signal']):self.assertEqual(g.loc[g.selected,'mean_fold_lead_mse_kw2'].iloc[0],g.mean_fold_lead_mse_kw2.min())
        self.assertEqual(model.profile.fit_end_utc,VALIDATION_START)
        with self.assertRaises(ValueError):fit_adaptive(pd.concat([train,data(pd.date_range(self.issue,periods=96,freq=STEP))]))

    def test_end_to_end_synthetic(self):
        idx=pd.DatetimeIndex([],tz='UTC')
        for y in (2015,2016,2017):
            idx=idx.append(pd.date_range(f'{y}-12-20',f'{y+1}-01-01',freq=STEP,tz=TZ,inclusive='left').tz_convert('UTC'))
        idx=idx.append(pd.date_range('2018-01-01','2019-01-01',freq=STEP,tz=TZ,inclusive='left').tz_convert('UTC'))
        f=data(idx);f['valid']=True;f['split']=np.where(idx.tz_convert(TZ).year<2018,'train','validation')
        f.loc[pd.Timestamp('2019-01-01',tz=TZ).tz_convert('UTC')]=[-999,-999,True,'test']
        f.index.name='timestamp_utc'
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'clean.csv';out=Path(d)/'out';f.to_csv(path)
            with contextlib.redirect_stdout(io.StringIO()):model,points,windows=run(path,out)
            self.assertEqual(len(points),90); self.assertEqual(len(windows),15)
            self.assertEqual(len(pd.read_csv(out/'calibration.csv')),404)
            self.assertEqual(len(pd.read_csv(out/'example_forecasts.csv')),2400)
            self.assertEqual(json.loads((out/'forecast_report.json').read_text())['validation_valid'],35040)
            for H in WINDOWS:self.assertTrue((windows[windows.horizon_intervals==H].n==35041-H).all())
            with self.assertRaises(FileExistsError):run(path,out)

if __name__=='__main__': unittest.main()
