"""Offline regression tests: run python -m unittest discover -s src/tests -p test_profiles_metrics.py."""
import sys
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plecs_profiles import make_case, load_day, LOAD_FILE, PV_FILE, sha256, TZ
from energy_metrics import COLS, evaluate, compare, read_steps


class ProfilesTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.model = self.root/'Micro-grid.plecs'
        self.model.write_text('"Load_UCSD_20180620" "PV_UCSD_20180620" P_BESS_ref_W Q_BESS_ref_var')
        self.clean = self.root/'clean.csv'

    def fixture(self, day):
        day = date.fromisoformat(day)
        start = pd.Timestamp(day,tz=TZ).tz_convert('UTC')
        end = pd.Timestamp(day+timedelta(days=1),tz=TZ).tz_convert('UTC')
        t = pd.date_range(start,end,freq='15min',inclusive='left')
        df = pd.DataFrame({'timestamp_utc':t, 'load_kw':30., 'load_kvar':9., 'pv_kw':5.,
                           'valid':True,'split':'validation' if day.year==2018 else 'test'})
        df.to_csv(self.clean,index=False)
        return df

    def test_days_and_endpoint(self):
        for day,n in [('2018-06-20',96),('2018-03-11',92),('2018-11-04',100)]:
            self.fixture(day)
            case,m = make_case(self.clean,self.model,day,self.root/'cases')
            self.assertEqual(m['intervals'],n)
            self.assertEqual(m['duration_sim_s'],15*n)
            self.assertEqual(m['duration_energy_h'],n*.25)
            a = pd.read_csv(case/LOAD_FILE)
            p = pd.read_csv(case/PV_FILE)
            self.assertEqual(len(a),n+1)
            self.assertEqual(len(p),n+1)
            self.assertEqual(a.time_s.iloc[-1],15*n)
            self.assertTrue((a.P_ref_W==30000).all())
            self.assertTrue((p.P_ref_W==5000).all())
            self.assertTrue((p.Q_ref_var==0).all())
            self.assertEqual(m['ideal_zero_dispatch']['load_kwh'],30*.25*n)
            self.assertEqual(sha256(case/'Micro-grid.plecs'),sha256(self.model))
            with self.assertRaises(FileExistsError):
                make_case(self.clean,self.model,day,self.root/'cases')

    def test_missing_and_invalid(self):
        a = self.fixture('2018-06-20')
        a.iloc[1:].to_csv(self.clean,index=False)
        with self.assertRaises(ValueError): load_day(self.clean,'2018-06-20')
        a.loc[1,'valid'] = False
        a.to_csv(self.clean,index=False)
        with self.assertRaises(ValueError): load_day(self.clean,'2018-06-20')

    def test_holdout(self):
        self.fixture('2019-06-20')
        with self.assertRaises(ValueError): load_day(self.clean,'2019-06-20')
        self.assertEqual(len(load_day(self.clean,'2019-06-20',True)[0]),96)


class MetricsTest(unittest.TestCase):
    def setUp(self):
        # Two 15-minute intervals: demand 30, PV 5, BESS idle, import 25 kW.
        self.df = pd.DataFrame([[0,0,0,0,0,0,0,0,0,0,0,0,0,.6],
                                [15,6.25,0,1.25,0,0,7.5,25,5,0,30,25,0,.6],
                                [30,12.5,0,2.5,0,0,15,25,5,0,30,25,0,.6]],columns=COLS)

    def test_metrics(self):
        r = evaluate(self.df,2,threshold_kw=20)
        self.assertTrue(r['approved'])
        self.assertEqual(r['metrics']['E_load_kWh'],15)
        self.assertEqual(r['metrics']['peak_import_kW'],25)
        self.assertEqual(r['metrics']['exceedance_kWh'],2.5)
        self.assertTrue(compare(self.df,self.df,2).passed.all())

    def test_incomplete_and_bad(self):
        with self.assertRaises(ValueError): evaluate(self.df.iloc[:-1],2)
        a = self.df.copy(); a.loc[1,'P_PCC_avg_kW'] = 20
        self.assertFalse(evaluate(a,2)['approved'])
        self.assertFalse(compare(a,self.df,2).passed.all())

    def test_read_steps(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            self.df.iloc[:1].to_csv(p/'initial.csv',index=False)
            self.df.iloc[1:].to_csv(p/'steps.csv',index=False)
            pd.testing.assert_frame_equal(read_steps(p/'steps.csv',p/'initial.csv'),self.df,check_dtype=False)


if __name__ == '__main__': unittest.main()
