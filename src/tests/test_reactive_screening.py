import sys
from pathlib import Path
from datetime import datetime, timezone, date
import tempfile
import unittest
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from reactive_screening import (simulate_day, daily_metrics, load_days, pareto_flags, run)
from reactive_control import ReactiveConfig

class ScreeningTests(unittest.TestCase):
    def cfg(self, mode='pv_only', threshold=35):
        return ReactiveConfig(threshold,mode,None,None,energy_model='quadratic')

    def test_causal_prefix_and_delay(self):
        a=np.array([[40.,0.],[40.,0.],[40.,0.]])
        b=a.copy(); b[1]=[50.,5.]
        t=datetime(2018,1,15,tzinfo=timezone.utc)
        x=simulate_day(t,a,self.cfg()); y=simulate_day(t,b,self.cfg())
        np.testing.assert_allclose(x[:,0],[0,5,5])
        np.testing.assert_allclose(y[:,0],[0,5,10])
        self.assertAlmostEqual(y[1,1],40.)

    def test_pv_only_delay_grid_charge(self):
        v=np.array([[40.,0.],[40.,45.],[40.,45.],[40.,0.],[40.,0.]])
        x=simulate_day(datetime.now(timezone.utc),v,self.cfg(threshold=50))
        np.testing.assert_allclose(x[:,0],[0,0,-5,-5,0])
        m=daily_metrics(date(2018,1,15),x,self.cfg(threshold=50))
        self.assertAlmostEqual(m['grid_charge_kwh'],1.25)
        self.assertAlmostEqual(m['throughput_kwh'],2.5)

    def test_daily_bounds_and_baseline(self):
        v=np.tile([100.,0.],(96,1)); t=datetime.now(timezone.utc)
        x=simulate_day(t,v,self.cfg(threshold=0))
        self.assertAlmostEqual(x[-1,2],.201)
        b=simulate_day(t,v)
        self.assertTrue((b[:,0]==0).all()); self.assertTrue((b[:,2]==.6).all())
        self.assertAlmostEqual(daily_metrics(date.today(),b,None)['peak_kw'],100)

    def test_dst_and_incomplete_and_holdout(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'clean.csv'; frames=[]
            for d,n in [('2018-03-11',92),('2018-11-04',100),('2018-01-15',95),('2019-01-01',96)]:
                idx=pd.date_range(pd.Timestamp(d,tz='America/Los_Angeles'),periods=n,freq='15min').tz_convert('UTC')
                frames.append(pd.DataFrame(dict(timestamp_utc=idx,load_kw=40.,pv_kw=0.,valid=True,split='test' if d.startswith('2019') else 'validation')))
            pd.concat(frames).sort_values('timestamp_utc').to_csv(p,index=False)
            days, excluded=load_days(p,'validation')
            self.assertEqual([len(v) for _,_,v in days],[92,100])
            self.assertEqual(len(excluded),363)
            with self.assertRaises(ValueError): load_days(p,'test')
            report=run(p,'validation',Path(tmp)/'out',thresholds=[35],modes=['pv_only'])
            self.assertEqual(len(report),2)
            self.assertEqual(report.days.tolist(),[2,2])
            with self.assertRaises(FileExistsError): run(p,'validation',Path(tmp)/'out')

    def test_pareto(self):
        s=pd.DataFrame({'daily_peak_p95_kw':[10,11,9], 'mean_throughput_kwh':[4,5,6], 'mean_abs_terminal_delta_kwh':[1,2,1]})
        self.assertEqual(pareto_flags(s),[True,False,True])

if __name__=='__main__': unittest.main()
