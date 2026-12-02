"""MPC-03 controller adapter tests; no PLECS required."""
import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from forecasting import STEP, SIGNALS, HistoricalProfile
from forecast_adaptive import AdaptiveForecast
from control_contract import ControlObservation
from mpc_control import MPCController


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.start = pd.Timestamp('2018-02-01T08:00:00Z')
        self.history = pd.DataFrame(np.tile([100.,10.],(97,1)),
            index=pd.date_range(self.start-97*STEP,periods=97,freq=STEP),columns=SIGNALS)
        training = self.history.copy()
        training.index = pd.date_range('2017-01-01',periods=97,freq=STEP,tz='UTC')
        self.model = AdaptiveForecast(HistoricalProfile.fit(training),(.98,.96),(.97,.91))

    def controller(self,start=None,history=None):
        return MPCController(self.start if start is None else start,
                             self.history if history is None else history,self.model)

    def obs(self,k=1,load=80.,pv=5.,start=None):
        issue=(self.start if start is None else start)+k*STEP
        return ControlObservation(k*15.,issue.to_pydatetime(),.6,999.,999.,0.,0.,
                                  load-pv,load,pv,0.,75.)

    def test_initial_zero_and_measured_means(self):
        c=self.controller()
        action,a=c.decide(None)
        self.assertEqual(action.p_ref_kw,0.)
        self.assertEqual(a['mpc_horizon'],0)
        action,a=c.decide(self.obs())
        self.assertEqual(a['mpc_horizon'],95)
        self.assertEqual(a['mpc_history_last_utc'],self.start.isoformat())
        self.assertAlmostEqual(a['mpc_forecast_load_kw'],100+.97*(80-100))
        self.assertAlmostEqual(a['mpc_forecast_pv_kw'],10+.91*(5-10))
        self.assertEqual(len(c.history),97)
        self.assertEqual(c.history.iloc[-1].tolist(),[80.,5.])
        self.assertLessEqual(abs(action.p_ref_kw),50.)

    def test_negative_pv_audited(self):
        c=self.controller(); c.decide(None)
        _,a=c.decide(self.obs(pv=-.01))
        self.assertEqual(a['mpc_observed_pv_avg_kw'],-.01)
        self.assertEqual(a['mpc_pv_floor_kw'],.01)
        self.assertEqual(c.history.iloc[-1].pv_kw,0.)

    def test_future_initial_history_rejected(self):
        bad=self.history.copy(); bad.loc[self.start]=[200.,0.]
        with self.assertRaisesRegex(ValueError,'future'):
            self.controller(history=bad)

    def test_missing_and_duplicate_observations(self):
        c=self.controller(); c.decide(None)
        with self.assertRaisesRegex(ValueError,'duplicate'):
            c.decide(self.obs(k=2))
        c.decide(self.obs())
        with self.assertRaisesRegex(ValueError,'duplicate'):
            c.decide(self.obs())

    def test_missing_history_falls_back(self):
        c=self.controller(history=self.history.iloc[:0]); c.decide(None)
        _,a=c.decide(self.obs())
        self.assertEqual(a['mpc_history_valid'],1)
        self.assertEqual(a['mpc_fallback_points'],95)

    def test_holdout_and_dst(self):
        with self.assertRaisesRegex(ValueError,'2018'):
            self.controller(start=pd.Timestamp('2019-01-01T08:00:00Z'))
        for date,n in [('2018-03-11',92),('2018-11-04',100)]:
            start=pd.Timestamp(date,tz='America/Los_Angeles').tz_convert('UTC')
            c=self.controller(start=start)
            self.assertEqual((c.end-c.start)/STEP,n)

if __name__=='__main__': unittest.main()
