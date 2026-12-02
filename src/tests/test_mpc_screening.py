import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from forecasting import HistoricalProfile,TZ,STEP
from forecast_adaptive import AdaptiveForecast
from forecast_evaluation import sha
from mpc_screening import (PILOT_DAYS,GRID,prepare_day,simulate_day,day_metrics,
                           summarize,get_day,run)


def synthetic(days):
    idx=pd.date_range('2017-12-25','2018-01-01',freq=STEP,tz=TZ,inclusive='left').tz_convert('UTC')
    for day in days:
        t=pd.Timestamp(day,tz=TZ); end=t+pd.DateOffset(days=1)
        idx=idx.union(pd.date_range(t.tz_convert('UTC')-97*STEP,end.tz_convert('UTC'),freq=STEP,inclusive='left'))
    local=idx.tz_convert(TZ); h=np.asarray(local.hour+local.minute/60)
    load=55+50*np.exp(-((h-15)/2.8)**2)+3*np.sin(np.arange(len(idx))*.1)
    pv=60*np.maximum(0,np.sin(np.pi*(h-6)/12))
    a=pd.DataFrame({'load_kw':load,'pv_kw':pv},index=idx)
    return a


def forecaster(a):
    return AdaptiveForecast(HistoricalProfile.fit(a.loc[a.index.tz_convert(TZ).year<2018]),(.98,.96),(.97,.91))


class ScreeningTests(unittest.TestCase):
    def setUp(self):
        self.day='2018-02-01'; self.a=synthetic([self.day]); self.model=forecaster(self.a)

    def test_grid_and_dst(self):
        self.assertEqual(len(GRID),27); self.assertEqual(len(PILOT_DAYS),16)
        a=synthetic(['2018-03-11','2018-11-04']); f=forecaster(a)
        for day,n in [('2018-03-11',92),('2018-11-04',100)]:
            idx,actual,p,fb=prepare_day(a,day,f)
            self.assertEqual(len(idx),n); self.assertEqual(len(p[-1]),1)
            self.assertEqual(len(p[1]),min(96,n-1))

    def test_holdout_and_missing(self):
        with self.assertRaises(ValueError): get_day(self.a,'2019-01-01')
        with self.assertRaises(ValueError): get_day(self.a.iloc[:-1],self.day)

    def test_causal_forecast_and_action(self):
        p=prepare_day(self.a,self.day,self.model,24)
        k=40; issue=p[0][k]; a=self.a.copy(); a.loc[a.index>=issue,'load_kw']+=100
        q=prepare_day(a,self.day,self.model,24)
        for j in range(1,k+1): np.testing.assert_array_equal(p[2][j],q[2][j])
        x=simulate_day(p,'mpc',(24,1.,.1)); y=simulate_day(q,'mpc',(24,1.,.1))
        np.testing.assert_allclose(x.bess_kw.iloc[:k+1],y.bess_kw.iloc[:k+1],atol=1e-8)
        self.assertAlmostEqual(y.pcc_kw.iloc[k]-x.pcc_kw.iloc[k],100)

    def test_closed_loop_balances(self):
        p=prepare_day(self.a,self.day,self.model,48)
        for policy,c in [('baseline',None),('reactive',None),('mpc',(48,1.,.1))]:
            x=simulate_day(p,policy,c); m=day_metrics(x)
            self.assertEqual(x.bess_kw.iloc[0],0)
            np.testing.assert_allclose(x.pcc_kw,x.net_kw-x.bess_kw,atol=1e-10)
            np.testing.assert_allclose(x.soc_after,x.soc_before-.0025*(x.bess_kw+x.loss_kw),atol=1e-10)
            np.testing.assert_allclose(x.peak_after_kw,np.maximum.accumulate(np.maximum(0,x.pcc_kw)))
            self.assertGreaterEqual(x.soc_after.min(),.201-1e-9)
            self.assertLessEqual(x.soc_after.max(),.899+1e-9)
            self.assertEqual(m['solves'],95 if policy=='mpc' else 0)

    def test_reactive_one_interval_delay(self):
        p=prepare_day(self.a,self.day,self.model,24)
        idx,actual,plans,flags=p
        actual=np.tile([70.,0.],(len(idx),1)); actual[40:42,0]=100.
        x=simulate_day((idx,actual,plans,flags),'reactive')
        self.assertEqual(x.bess_kw.iloc[40],0)
        self.assertAlmostEqual(x.bess_kw.iloc[41],20.)

    def test_end_to_end(self):
        a=synthetic(PILOT_DAYS)
        with tempfile.TemporaryDirectory() as td:
            base=Path(td); clean=base/'clean.csv'; rep=base/'report.json'; out=base/'out'
            raw=a.copy(); raw.insert(0,'timestamp_utc',raw.index.astype(str)); raw['valid']=True
            raw['split']=np.where(raw.index.tz_convert(TZ).year<2018,'train','validation')
            raw.to_csv(clean,index=False)
            names=('forecasting.py','forecast_evaluation.py','forecast_adaptive.py','forecast_adaptive_evaluation.py')
            src=Path(__file__).resolve().parents[1]
            report=dict(training_years=[2015,2016,2017],validation_year=2018,holdout_year=2019,
                fit_end_utc=pd.Timestamp('2018-01-01',tz=TZ).tz_convert('UTC').isoformat(),timezone=TZ,
                lambdas={'historical_adaptive':{'load_kw':.98,'pv_kw':.96},'daily_adaptive':{'load_kw':.97,'pv_kw':.91}},
                input_sha256=sha(clean),source_sha256={n:sha(src/n) for n in names})
            rep.write_text(json.dumps(report),encoding='utf-8')
            with contextlib.redirect_stdout(io.StringIO()): d,s=run(clean,rep,out,((24,1.,.1),))
            self.assertEqual(len(d),48); self.assertEqual(len(s),3)
            self.assertEqual(len(pd.read_csv(out/'example_trajectories.csv')),576)
            self.assertEqual(s.loc[s.configuration.str.startswith('mpc'),'solves'].iloc[0],1520)
            self.assertEqual(len(list(out.iterdir())),4)
            with self.assertRaises(FileExistsError): run(clean,rep,out,((24,1.,.1),))

if __name__=='__main__': unittest.main()
