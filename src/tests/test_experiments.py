"""Runner integration tests with a simulated RPC server (no PLECS needed)."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
import xmlrpc.client
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments import run_experiment, check_case, MODEL, FILES
from plecs_profiles import sha256, LOAD_FILE, PV_FILE, BESS_FILE
from energy_metrics import COLS
from plecs_interface import CHANNELS


class FakeRPC:
    def __init__(self, already_open=False):
        self.plecs = self
        self.loaded = already_open
        self.loads = []
        self.closes = []

    def get(self, name):
        if self.loaded:
            return {'Name': name}
        raise xmlrpc.client.Fault(1, 'Model not open')

    def load(self, filename):
        self.loaded = True
        self.loads.append(Path(filename))

    def close(self, name):
        self.loaded = False
        self.closes.append(name)

    def __call__(self, method):
        return lambda: None


class FakePlant:
    def __init__(self, fail_at=None, **kwargs):
        self.fail_at = fail_at
        self.reset()

    def reset(self):
        self.k = 0
        # RPC samples include instantaneous channels as well as energy metrics.
        self.obs = dict.fromkeys(CHANNELS, 0.0)
        self.obs['SOC_pu'] = .6

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def step(self, p):
        if self.k == self.fail_at:
            raise RuntimeError('simulated timeout')
        initial = self.obs.copy()
        start = self.k * 15.0
        self.k += 1
        stop = self.k * 15.0
        # Synthetic lossless AC bar. 40 kW load, 5 kW PV, 0 kW BESS.
        if p != 0:
            raise ValueError('fake only supports zero policy')
        self.obs.update(E_import_kWh=self.k*8.75, E_PV_kWh=self.k*1.25,
                        E_load_kWh=self.k*10, P_PCC_avg_kW=35,
                        P_PV_avg_kW=5, P_load_avg_kW=40, P_peak_kW=35,
                        # Deliberately different boundary readings distinguish
                        # instantaneous W from completed interval means in kW.
                        P_load_meas_W=42000., P_PV_meas_W=6000.,
                        P_PCC_meas_W=36000., P_BESS_W=0.)
        final = self.obs.copy()
        return SimpleNamespace(start_s=start, stop_s=stop, initial=initial, final=final,
            runtime_rpc_s=.01, as_record=lambda: {'time_s':stop, 'P_ref_kW':p,
                **final, 'runtime_rpc_s':.01})


def build_case(root, day='2018-03-11', n=92):
    root.mkdir()
    first = pd.Timestamp(day, tz='America/Los_Angeles').tz_convert('UTC')
    t = np.arange(n+1)*15.0
    pd.DataFrame({'timestamp_utc':pd.date_range(first, periods=n, freq='15min'),
                  'load_kw':40.0, 'pv_kw':5.0, 'start_sim_s':t[:-1],
                  'stop_sim_s':t[1:]}).to_csv(root/'timeline.csv', index=False)
    pd.DataFrame({'time_s':t, 'P_ref_W':40000.0}).to_csv(root/LOAD_FILE, index=False)
    for name, p in ((PV_FILE,5000.0), (BESS_FILE,0.0)):
        pd.DataFrame({'time_s':t,'P_ref_W':p,'Q_ref_var':0.0}).to_csv(root/name, index=False)
    (root/(MODEL+'.plecs')).write_text('Plecs {\n  Name "Micro-grid"\n}\n', encoding='utf-8')
    m = {'local_date':day,'split':'test' if day.startswith('2019') else 'validation',
         'intervals':n,'ts_sim_s':15.0,'alpha':60.0,'dt_h':.25,
         'duration_sim_s':n*15,'duration_energy_h':n*.25,
         'start_utc':first.isoformat(),'end_utc':(first+pd.Timedelta(minutes=15*n)).isoformat(),
         'model':MODEL+'.plecs','model_sha256':sha256(root/(MODEL+'.plecs')),
         'input_sha256':{f:sha256(root/f) for f in FILES}}
    (root/'manifest.json').write_text(json.dumps(m), encoding='utf-8')
    return root


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.case = build_case(self.root/'case')
        self.rpc = FakeRPC()

    def run_case(self, name='run', **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            return run_experiment(self.root/name, case=self.case,
                proxy_factory=lambda *a, **k:self.rpc,
                plant_factory=kwargs.pop('plant_factory', FakePlant), **kwargs)

    def test_short_run_and_regression(self):
        report = self.run_case(steps=4)
        self.assertTrue(report['approved'])
        self.assertEqual(report['metrics']['E_load_kWh'],40)
        self.assertEqual(report['metrics']['peak_import_kW'],35)
        self.assertEqual(len(pd.read_csv(self.root/'run'/'daily_energy.csv')),5)
        self.assertEqual(self.rpc.loads[0],self.root/'run'/'plant'/(MODEL+'.plecs'))
        self.assertEqual(self.rpc.closes,[MODEL])
        self.assertFalse((self.case/'steps.csv').exists())
        reference = self.root/'run'/'daily_energy.csv'
        second = self.run_case('regression',steps=4,reference_energy=reference)
        self.assertTrue(second['checks']['reference_regression'])

    def test_full_dst_horizon(self):
        report = self.run_case()
        self.assertEqual(report['metrics']['intervals'],92)
        self.assertEqual(report['metrics']['duration_h'],23)

    def test_modified_profile_rejected_before_rpc(self):
        with (self.case/LOAD_FILE).open('a') as f:
            f.write('\n')
        with self.assertRaisesRegex(ValueError,'hash mismatch'):
            self.run_case(steps=4)
        self.assertEqual(self.rpc.loads,[])

    def test_partial_records_on_failure(self):
        with self.assertRaisesRegex(RuntimeError,'simulated timeout'):
            self.run_case(steps=4,plant_factory=lambda **kw:FakePlant(fail_at=2,**kw))
        folder = self.root/'run'
        status = json.loads((folder/'status.json').read_text())
        self.assertEqual(status['state'],'failed')
        self.assertEqual(status['completed_steps'],2)
        self.assertEqual(len(pd.read_csv(folder/'steps.csv')),2)
        self.assertFalse((folder/'metrics.json').exists())
        self.assertTrue((folder/'error.txt').exists())
        self.assertEqual(self.rpc.closes,[])

    def test_existing_model_not_closed(self):
        self.rpc.loaded = True
        with self.assertRaisesRegex(RuntimeError,'already open'):
            self.run_case(steps=4)
        self.assertEqual(self.rpc.loads,[])
        self.assertEqual(self.rpc.closes,[])

    def test_no_overwrite(self):
        self.run_case(steps=1)
        with self.assertRaises(FileExistsError):
            self.run_case(steps=1)

    def test_holdout_and_excess_horizon(self):
        holdout = build_case(self.root/'holdout','2019-06-20',96)
        with self.assertRaisesRegex(ValueError,'2019 reserved'):
            check_case(holdout)
        self.assertEqual(check_case(holdout,True)[0]['split'],'test')
        with self.assertRaisesRegex(ValueError,'exceeds'):
            self.run_case(steps=93)
        self.assertEqual(self.rpc.loads,[])


if __name__ == '__main__':
    unittest.main()
