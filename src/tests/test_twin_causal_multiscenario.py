"""DT10 reduction and cache audits, independent of PLECS and real data."""
from pathlib import Path
import sys
import unittest
import pandas as pd
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from twin_causal_multiscenario import reference_grid,cached_seed42,validate_metrics,reduce_results


def fixture():
    sample=pd.DataFrame([dict(sample_id=1,local_date='2018-02-01',sample_weight=2.,first_mpc_kw=5.,first_reactive_kw=0.,soc_pu=.6,horizon=3,peak_hist_kw=50.)])
    refs=pd.DataFrame([dict(sample_id=1,scenario_index=i,mode=mode,first_mpc_kw=5.,first_reactive_kw=0.,pool_size=2,pool_level='slot',scenario_seed=41+i,donor_index=i,donor_issue_utc=f'2018-01-0{i}T08:00:00+00:00',donor_window_end_utc=f'2018-01-0{i+1}T08:00:00+00:00',historical_delta_kw=2.,mpc_kw=62.,reactive_kw=60.,delta_kw=2.,delta_lower_kw=2.,delta_upper_kw=2.) for mode in ('pv_only','grid_relaxed') for i in (1,2)])
    f=pd.DataFrame([dict(sample_id=1,scenario_index=i,branch=b,peak_kw=z,first_reference_kw=5. if b[0]=='M' else 0.,soc_initial_pu=.6,soc_min_pu=.5,soc_max_pu=.6,balance_residual_kwh=0.,intervals=3) for i,peaks in ((1,(63.,66.,61.,64.)),(2,(70.,63.,65.,62.))) for b,z in zip(('MM','MR','RR','RM'),peaks)])
    # Cache schema matches DT08B, one deterministic pair per continuation.
    e=pd.DataFrame([dict(sample_id=1,scenario_seed=42,p_mpc=p,n_pairs=1,mode=mode,donor_issue_utc='2018-01-01T08:00:00+00:00',donor_window_end_utc='2018-01-02T08:00:00+00:00',virtual_mpc_kw=62.,virtual_reactive_kw=60.,historical_delta_kw=2.,mc_mpc_kw=m,mc_reactive_kw=r) for mode in ('pv_only','grid_relaxed') for p,m,r in ((0.,66.,61.),(1.,63.,64.))])
    m=f[f.scenario_index==1].drop(columns='scenario_index').copy();m['scenario_seed']=42;m['p_mpc']=m.branch.str[1].eq('M').astype(float);m['pair_id']=1;m['first_policy']=np.where(m.branch.str[0]=='M','mpc','reactive');m=m.drop(columns='branch')
    return sample,refs,f,e,m

class DT10Tests(unittest.TestCase):
    def test_prefix_and_small_pool(self):
        s,r,*_=fixture();self.assertEqual(len(reference_grid(r,s,8)),4)
    def test_future_and_duplicate_rejected(self):
        s,r,*_=fixture();r.loc[r.scenario_index==2,'donor_window_end_utc']='2018-03-01T08:00:00+00:00'
        with self.assertRaises(ValueError):reference_grid(r,s,8)
        s,r,*_=fixture();r.loc[r.scenario_index==2,'donor_index']=1
        with self.assertRaises(ValueError):reference_grid(r,s,8)
    def test_four_branches_and_averaging(self):
        s,r,f,*_=fixture();d,z=reduce_results(f,r,s,(1,4,8));g=d[d['mode']=='pv_only'].set_index(['strategy','requested_s'])
        self.assertEqual(g.loc[('pure',1),'mean_delta_kw'],2.)
        self.assertEqual(g.loc[('reactive_continuation',1),'mean_delta_kw'],5.)
        self.assertEqual(g.loc[('mpc_continuation',1),'mean_delta_kw'],-1.)
        self.assertEqual(g.loc[('mpc_continuation',8),'mean_delta_kw'],3.5)
        self.assertEqual(g.loc[('mpc_continuation',8),'effective_s'],2)
        self.assertEqual(g.loc[('mpc_continuation',8),'selection_regret_kw'],0.)
    def test_reactive_only(self):
        s,r,f,*_=fixture();d,_=reduce_results(f[f.branch.isin(['MR','RR'])],r,s,(1,8));self.assertEqual(set(d.strategy),{'reactive_continuation'})
    def test_cache_consistency(self):
        s,r,f,e,m=fixture();row=next(s.itertuples(index=False));h=r[r.scenario_index==1].set_index('mode');c=cached_seed42(row,h,e,m,(0.,1.));validate_metrics(c,row,h,(0.,1.));self.assertEqual(len(c),4);self.assertEqual(c.new_mpc_solves.sum(),0)
        m.loc[m.first_policy=='mpc','first_reference_kw']=4.
        with self.assertRaises(RuntimeError):cached_seed42(row,h,e,m,(0.,1.))
    def test_relaxed_bound(self):
        s,r,f,*_=fixture();g=f[f.scenario_index==1].copy();g.loc[g.branch=='MM','peak_kw']=59.
        with self.assertRaises(ValueError):validate_metrics(g,next(s.itertuples(index=False)),r[r.scenario_index==1].set_index('mode'),(0.,1.))
    def test_duplicate_and_missing_branch(self):
        s,r,f,*_=fixture()
        with self.assertRaises(ValueError):reduce_results(pd.concat([f,f.iloc[:1]]),r,s,(1,8))
        with self.assertRaises(ValueError):reduce_results(f.iloc[:-1],r,s,(1,8))

if __name__=='__main__':unittest.main()
