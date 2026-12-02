import sys, unittest, tempfile, json
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from forecast_uncertainty import ResidualLibrary, STEP, TZ, audit

class UncertaintyTests(unittest.TestCase):
    def setUp(self):
        self.issues=pd.to_datetime(['2018-01-01 08:00Z','2018-01-02 08:00Z','2018-01-03 08:00Z','2018-01-04 14:00Z'],utc=True)
        self.nom=np.zeros((4,96,2));self.nom[:,:,0]=np.array([50,100,110,50])[:,None]
        self.err=np.zeros_like(self.nom);self.err[:,:,0]=np.array([1,2,3,4])[:,None];self.err[:,:,1]=np.array([0,5,6,0])[:,None]
        self.fb=np.zeros((4,96),bool)
        self.report=dict(method='daily_adaptive',error_sign='actual_minus_forecast',calibration_year=2018,holdout_year=2019,fit_years=[2015,2016,2017],timezone=TZ,signals=['load_kw','pv_kw'],horizon_intervals=96,interval_minutes=15,residual_library_saved=True,lambdas={'load_kw':.97,'pv_kw':.91},n_complete_windows=4,fallback_points=0,first_issue_utc=self.issues[0].isoformat(),last_issue_utc=self.issues[-1].isoformat())
        self.lib=ResidualLibrary(self.issues,self.nom,self.err,self.fb,self.report)
    def forecast(self,load=100,pv=0,h=24,issue='2019-01-01 08:00Z'):
        i=pd.Timestamp(issue);idx=pd.date_range(i,periods=h,freq=STEP)
        return pd.DataFrame(dict(issue_utc=i,lead_intervals=np.arange(1,h+1),load_kw=load,pv_kw=pv),index=idx)
    def test_joint_and_conditioning(self):
        r=self.lib.generate(self.forecast(),seed=5);i=r.metadata['donor_index'];self.assertIn(i,[1,2]);self.assertEqual(r.metadata['pool_size'],2)
        np.testing.assert_array_equal(r.frame[['sampled_load_error_kw','sampled_pv_error_kw']],self.err[i,:24]);np.testing.assert_allclose(r.frame.net_kw,r.frame.load_kw-r.frame.pv_kw)
    def test_repeat_and_order(self):
        a=self.lib.generate(self.forecast(),seed=7);self.lib.generate(self.forecast(load=50),seed=99);b=self.lib.generate(self.forecast(),seed=7);self.assertEqual(a.metadata,b.metadata);pd.testing.assert_frame_equal(a.frame,b.frame)
    def test_pool_fallback(self):
        r=self.lib.generate(self.forecast(issue='2019-01-01 14:00Z'),seed=5);self.assertEqual(r.metadata['pool_level'],'slot_only')
    def test_clipping(self):
        r=self.lib.generate(self.forecast(load=160,pv=65),seed=5);self.assertTrue((r.frame.pv_kw==65.31).all());self.assertEqual(r.metadata['pv_upper_clips'],24)
        e=self.err.copy();e[0,:,0]=-49;lib=ResidualLibrary(self.issues,self.nom,e,self.fb,self.report);r=lib.generate(self.forecast(load=1),seed=5);self.assertTrue((r.frame.load_kw==0).all());self.assertEqual(r.metadata['load_lower_clips'],24)
    def test_reject_precalibration_and_bad_input(self):
        for f in [self.forecast(issue='2018-12-31 08:00Z'),self.forecast(load=-1),self.forecast(h=97),self.forecast().iloc[::-1]]:
            with self.assertRaises(ValueError):self.lib.generate(f,seed=1)
        with self.assertRaises(ValueError):self.lib.generate(self.forecast(),seed=-1)
    def test_library_checks(self):
        with self.assertRaises(ValueError):ResidualLibrary(self.issues,self.nom,self.err,self.fb,{**self.report,'error_sign':'forecast_minus_actual'})
        with self.assertRaises(ValueError):ResidualLibrary(self.issues,self.nom,self.err[:,:95],self.fb,self.report)
        with self.assertRaises(ValueError):ResidualLibrary(self.issues+pd.Timedelta(days=365),self.nom,self.err,self.fb,self.report)
    def test_npz_and_audit(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);np.savez_compressed(p/'library.npz',issue_utc_ns=self.issues.as_unit('ns').asi8,nominal_kw=self.nom,errors_kw=self.err,fallback=self.fb);(p/'report.json').write_text(json.dumps(self.report));lib=ResidualLibrary.load(p/'library.npz',p/'report.json');audit(lib,p/'out',1)
            self.assertEqual(len(pd.read_csv(p/'out/pool_support.csv')),576);self.assertEqual(len(pd.read_csv(p/'out/smoke_metadata.csv')),24);self.assertEqual(len(pd.read_csv(p/'out/smoke_trajectories.csv')),1344)
            with self.assertRaises(FileExistsError):audit(lib,p/'out',1)
if __name__=='__main__':unittest.main()
