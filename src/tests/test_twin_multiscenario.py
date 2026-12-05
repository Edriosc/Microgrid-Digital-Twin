import sys
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from twin_multiscenario import nested_scenarios, reduce_prefixes, aggregate
from forecast_uncertainty import ResidualLibrary, TZ, STEP


def library_and_nominal(n=5):
    # Synthetic completed windows, all same local slot and peak class.
    issues=pd.date_range('2018-01-01 06:00',periods=n,freq='D',tz=TZ).tz_convert('UTC')
    nom=np.full((n,96,2),10.);nom[:,:,0]=60.
    errors=np.zeros_like(nom);errors[:,:,0]=np.arange(n)[:,None]
    report=dict(method='daily_adaptive',error_sign='actual_minus_forecast',calibration_year=2018,holdout_year=2019,
        fit_years=[2015,2016,2017],timezone=TZ,signals=['load_kw','pv_kw'],horizon_intervals=96,interval_minutes=15,
        residual_library_saved=True,lambdas={'load_kw':.97,'pv_kw':.91},n_complete_windows=n,fallback_points=0,
        first_issue_utc=issues[0].isoformat(),last_issue_utc=issues[-1].isoformat())
    lib=ResidualLibrary(issues,nom,errors,np.zeros((n,96),bool),report)
    start=pd.Timestamp('2018-01-10',tz=TZ).tz_convert('UTC');issue=start+24*STEP
    idx=pd.date_range(issue,periods=4,freq=STEP)
    f=pd.DataFrame(dict(issue_utc=issue,lead_intervals=np.arange(1,5),load_kw=60.,pv_kw=10.,net_kw=50.),index=idx)
    return lib,f,start


def records(sid=1, hist=2., deltas=(-1.,-4.,2.,5.,5.)):
    return pd.DataFrame([dict(sample_id=sid,mode='pv_only',scenario_index=i,donor_index=i if i else None,pool_size=4 if i else None,
        delta_kw=d,delta_lower_kw=d-1e-9,delta_upper_kw=d+1e-9,mpc_kw=80+d,reactive_kw=80.,historical_delta_kw=hist,
        historical_preference='reactive' if hist>0 else 'mpc',elapsed_oracle_s=.1) for i,d in enumerate(deltas)])


class TestMultiscenario(unittest.TestCase):
    def test_nested_and_seed42(self):
        lib,f,start=library_and_nominal()
        small=list(nested_scenarios(lib,f,start,1));large=list(nested_scenarios(lib,f,start,4))
        original=lib.generate_development(f,seed=42,episode_start=start)
        pd.testing.assert_frame_equal(small[0][1].frame,original.frame)
        self.assertEqual(small[0][1].metadata,large[0][1].metadata)
        self.assertEqual(len({v.metadata['donor_index'] for _,v in large}),4)
        self.assertEqual([v.metadata['donor_index'] for _,v in large], [v.metadata['donor_index'] for _,v in nested_scenarios(lib,f,start,4)])

    def test_exhaustion(self):
        lib,f,start=library_and_nominal(3)
        a=list(nested_scenarios(lib,f,start,32))
        self.assertEqual(len(a),3);self.assertEqual({v.metadata['donor_index'] for _,v in a},{0,1,2})

    def test_chronology(self):
        lib,f,_=library_and_nominal()
        start=pd.Timestamp('2018-01-03',tz=TZ).tz_convert('UTC'); issue=start+24*STEP
        f.index=pd.date_range(issue,periods=len(f),freq=STEP);f['issue_utc']=issue
        a=list(nested_scenarios(lib,f,start,32))
        self.assertEqual(len(a),1)
        self.assertTrue(all(pd.Timestamp(v.metadata['donor_window_end_utc'])<=start for _,v in a))

    def test_average_then_select_and_regret(self):
        x=reduce_prefixes(records(),(0,1,4,8)).set_index('requested_s')
        self.assertEqual(x.loc[0,'selected'],'mpc');self.assertEqual(x.loc[0,'effective_s'],0)
        self.assertEqual(x.loc[1,'selection_regret_kw'],2.)
        self.assertEqual(x.loc[4,'selected'],'reactive');self.assertEqual(x.loc[4,'selection_regret_kw'],0.)
        self.assertEqual(x.loc[4,'mean_delta_kw'],2.)
        self.assertEqual(x.loc[8,'effective_s'],4);self.assertTrue(x.loc[8,'pool_exhausted'])

    def test_tie_bounds(self):
        g=records(deltas=(0.,0.,0.,0.,0.));x=reduce_prefixes(g,(0,1,4))
        self.assertTrue(x.selected.eq('mpc').all());self.assertTrue(x.preference.eq('unresolved_or_tie').all())

    def test_duplicate_rejected(self):
        g=records();g.loc[2,'donor_index']=1
        with self.assertRaises(ValueError):reduce_prefixes(g,(0,4))

    def test_weighted_summary(self):
        x=reduce_prefixes(pd.concat([records(),records(2,-3.)]),(0,4))
        s=pd.DataFrame(dict(sample_id=[1,2],local_date=['2018-01-01','2018-01-02'],sample_weight=[1.,3.]))
        a=aggregate(x,s).set_index('requested_s')
        self.assertAlmostEqual(a.loc[4,'selection_regret_kw'],2.25)
        self.assertAlmostEqual(a.loc[4,'always_mpc_regret_kw'],.5)
        self.assertAlmostEqual(a.loc[4,'incremental_regret_kw'],1.75)

if __name__=='__main__':unittest.main()
