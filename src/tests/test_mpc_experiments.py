"""Exercise the MPC option of the existing RPC runner without PLECS."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from test_experiments import FakeRPC, FakePlant, build_case
from experiments import run_experiment
from forecasting import STEP, SIGNALS, HistoricalProfile
from forecast_adaptive import AdaptiveForecast
from mpc_control import MPCController


class MPCExperimentTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.case=build_case(self.root/'case')
        path=self.case/'manifest.json'
        m=json.loads(path.read_text())
        m['clean_sha256']='synthetic'
        path.write_text(json.dumps(m))
        self.start=pd.Timestamp(m['start_utc'])
        self.history=pd.DataFrame(np.tile([40.,5.],(97,1)),
            index=pd.date_range(self.start-97*STEP,periods=97,freq=STEP),columns=SIGNALS)
        train=self.history.copy()
        train.index=pd.date_range('2017-01-01',periods=97,freq=STEP,tz='UTC')
        self.controller=MPCController(self.start,self.history,
            AdaptiveForecast(HistoricalProfile.fit(train),(.98,.96),(.97,.91)))
        self.rpc=FakeRPC()

    def run_case(self, **kwargs):
        return run_experiment(self.root/'run',case=self.case,steps=4,mpc=True,
            proxy_factory=lambda *a,**k:self.rpc,plant_factory=FakePlant,**kwargs)

    def test_mpc_runner_uses_completed_means(self):
        with patch('mpc_control.load_controller',return_value=(self.controller,{'bess_model':{}})) as loader:
            with contextlib.redirect_stdout(io.StringIO()):
                report=self.run_case()
        self.assertTrue(report['approved'])
        loader.assert_called_once()
        x=pd.read_csv(self.root/'run'/'steps.csv')
        self.assertEqual(x.mpc_horizon.tolist(),[0,91,90,89])
        self.assertEqual(x.P_ref_kW.tolist(),[0.,0.,0.,0.])
        self.assertTrue(pd.isna(x.mpc_observed_load_avg_kw.iloc[0]))
        self.assertEqual(x.mpc_observed_load_avg_kw.iloc[1:].tolist(),[40.]*3)
        self.assertEqual(x.mpc_observed_pv_avg_kw.iloc[1:].tolist(),[5.]*3)
        self.assertEqual(x.mpc_forecast_net_kw.iloc[1:].tolist(),[35.]*3)
        self.assertEqual(x.decision_load_kw.iloc[1:].tolist(),[42.]*3)
        self.assertEqual(x.decision_pv_kw.iloc[1:].tolist(),[6.]*3)
        self.assertEqual(x.decision_pcc_kw.iloc[1:].tolist(),[36.]*3)
        self.assertEqual(len(pd.read_csv(self.root/'run'/'mpc_initial_history.csv')),97)
        self.assertEqual(json.loads((self.root/'run'/'experiment.json').read_text())['policy'],'mpc')
        self.assertEqual(len(self.rpc.closes),1)

    def test_provenance_failure_precedes_rpc(self):
        with patch('mpc_control.load_controller',side_effect=ValueError('hash mismatch')):
            with self.assertRaisesRegex(ValueError,'hash mismatch'):
                self.run_case()
        self.assertEqual(self.rpc.loads,[])

    def test_holdout_remains_blocked(self):
        self.case=build_case(self.root/'testcase','2019-06-20',96)
        with self.assertRaisesRegex(ValueError,'only 2018'):
            self.run_case(allow_test=True)
        self.assertEqual(self.rpc.loads,[])

if __name__=='__main__': unittest.main()
