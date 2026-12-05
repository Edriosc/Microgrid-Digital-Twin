"""Probability sample checks; does not require the simulation stack."""
from pathlib import Path
import sys
import unittest
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from twin_sampling import KEY,eligible_population,sample_population

class SamplingTests(unittest.TestCase):
    def setUp(self):
        rows=[]
        for month in (1,2):
            for day in range(1,5):
                for h,n in ((0,2),(6,3),(12,6),(18,9)):
                    for i in range(n):
                        rows.append(dict(local_date=f'2018-{month:02d}-{day:02d}',boundary=h*4+i+1,local_hour=h,
                            source_policy='mpc' if i%2 else 'reactive',same_action=False,virtual_status='evaluated',net_mae_kw=i))
        self.b=pd.DataFrame(rows)
        self.o=pd.concat([self.b[KEY].assign(trajectory=k,mode=m,scenario_seed=42 if k=='virtual' else np.nan,preference='mpc') for k in ('realized','virtual') for m in ('pv_only','grid_relaxed')],ignore_index=True)
        self.pop=eligible_population(self.b,self.o)

    def test_strata_and_probability(self):
        s=sample_population(self.pop,days_per_month=2,states_per_day=6)
        self.assertEqual(len(s),24);self.assertEqual(s.local_date.nunique(),4)
        self.assertTrue((s.groupby('local_date').time_stratum.nunique()==4).all())
        np.testing.assert_allclose(s.inclusion_probability,.5*s.cell_sample_size/s.cell_size)
        np.testing.assert_allclose(s.sample_weight,1/s.inclusion_probability)
        self.assertAlmostEqual(s.sample_weight.sum(),len(self.pop))
        self.assertFalse(s.duplicated(KEY).any())

    def test_reproducibility_and_order(self):
        a=sample_population(self.pop,days_per_month=2)
        b=sample_population(self.pop.sample(frac=1,random_state=13),days_per_month=2)
        pd.testing.assert_frame_equal(a,b)
        c=sample_population(self.pop,days_per_month=2,seed=43)
        self.assertFalse(a[KEY].equals(c[KEY]))

    def test_oracle_outcomes_do_not_change_sample(self):
        a=sample_population(self.pop,days_per_month=2)
        changed=self.o.assign(preference='reactive',delta_kw=99.)
        b=sample_population(eligible_population(self.b,changed),days_per_month=2)
        pd.testing.assert_frame_equal(a,b)

    def test_eligibility_and_missing_reference(self):
        b=self.b.copy();b.loc[0,'same_action']=True;b.loc[1,'virtual_status']='no_pre_day_donors'
        self.assertEqual(len(eligible_population(b,self.o)),len(b)-2)
        with self.assertRaises(ValueError):eligible_population(self.b,self.o.iloc[1:])
        with self.assertRaises(ValueError):eligible_population(pd.concat([self.b,self.b.iloc[:1]]),self.o)
        with self.assertRaises(ValueError):eligible_population(self.b.assign(local_date='2019-01-01'),self.o)

    def test_small_day_census(self):
        p=self.pop.groupby('local_date').head(2)
        s=sample_population(p,days_per_month=10)
        self.assertEqual(len(s),len(p));self.assertTrue((s.sample_weight==1).all())

if __name__=='__main__': unittest.main()
