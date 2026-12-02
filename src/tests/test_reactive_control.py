"""Unit and mocked-runner tests; no PLECS server needed."""
import contextlib
from datetime import datetime, timezone, timedelta
from dataclasses import replace
import io
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace

import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from control_contract import ControlObservation
from reactive_control import ReactiveConfig, decide
from experiments import run_experiment
from energy_metrics import COLS
from test_experiments import FakeRPC, build_case

START = datetime(2018, 1, 15, 8, tzinfo=timezone.utc)
CFG = ReactiveConfig(35., 'pv_only', .95, .95)


def observation(net=40., soc=.6, p_bess=0.):
    s = dict(SOC_pu=soc, P_load_meas_W=net*1000, P_PV_meas_W=0.,
             P_PCC_meas_W=(net-p_bess)*1000, P_BESS_W=p_bess*1000,
             P_PCC_avg_kW=net-p_bess, P_load_avg_kW=net, P_PV_avg_kW=0.,
             P_BESS_avg_kW=p_bess, P_peak_kW=max(0.,net-p_bess))
    return ControlObservation.from_sample(15., s, START, 60.)


class ReactiveTests(unittest.TestCase):
    def test_initial_and_time(self):
        self.assertEqual(decide(None, CFG).p_ref_kw, 0.)
        o = observation()
        self.assertEqual(o.timestamp_utc, START+timedelta(minutes=15))
        self.assertEqual(o.net_kw,40.)

    def test_discharge_independent_of_previous_dispatch(self):
        self.assertEqual(decide(observation(45., p_bess=9.), CFG).p_ref_kw,10.)
        self.assertEqual(decide(observation(45., p_bess=0.), CFG).p_ref_kw,10.)
        self.assertEqual(decide(observation(120.), CFG).p_ref_kw,50.)

    def test_charging_modes(self):
        self.assertEqual(decide(observation(20.), CFG).p_ref_kw,0.)
        self.assertEqual(decide(observation(-8.), CFG).p_ref_kw,-8.)
        grid=replace(CFG,charge_mode='grid_headroom')
        self.assertEqual(decide(observation(20.), grid).p_ref_kw,-15.)
        self.assertEqual(decide(observation(-80.), grid).p_ref_kw,-50.)

    def test_energy_and_soc_limits(self):
        self.assertAlmostEqual(decide(observation(70.,.21), CFG).p_ref_kw,3.8)
        self.assertAlmostEqual(decide(observation(-30.,.89), CFG).p_ref_kw,-1/(.95*.25))
        self.assertEqual(decide(observation(70.,.20), CFG).p_ref_kw,0.)
        self.assertEqual(decide(observation(-30.,.90), CFG).p_ref_kw,0.)

    def test_invalid_config(self):
        for kwargs in ({'threshold_kw':-1}, {'eta_charge':0}, {'charge_mode':'other'}, {'threshold_kw':float('nan')}):
            with self.assertRaises(ValueError):
                replace(CFG, **kwargs)

    def test_nonfinite_measurement_rejected(self):
        with self.assertRaises(ValueError):
            observation(float('nan'))


class ReactiveFakePlant:
    """Energy-consistent, lossless fake AC plant for integration testing."""
    def __init__(self, profile, **kwargs):
        self.profile = profile
        self.reset()

    def reset(self):
        self.k=0
        self.obs=dict.fromkeys(COLS[1:],0.)
        self.obs.update(SOC_pu=.6, P_load_meas_W=0., P_PV_meas_W=0., P_PCC_meas_W=0.,P_BESS_W=0.)

    def __enter__(self): return self
    def __exit__(self,*args): pass

    def step(self, p):
        initial=self.obs.copy()
        k=self.k
        load,pv=self.profile[k]
        pcc=load-pv-p
        for name,v in [('E_import_kWh',max(pcc,0)),('E_export_kWh',max(-pcc,0)),('E_PV_kWh',pv),('E_discharge_kWh',max(p,0)),('E_charge_kWh',max(-p,0)),('E_load_kWh',load)]:
            self.obs[name]+=v*.25
        self.obs.update(P_PCC_avg_kW=pcc,P_PV_avg_kW=pv,P_BESS_avg_kW=p,P_load_avg_kW=load,
                        P_peak_kW=max(self.obs['P_peak_kW'],pcc), SOC_pu=self.obs['SOC_pu']-p*.25/100.,
                        P_load_meas_W=load*1000,P_PV_meas_W=pv*1000,P_PCC_meas_W=pcc*1000,P_BESS_W=p*1000)
        self.k+=1
        final=self.obs.copy()
        return SimpleNamespace(start_s=k*15., stop_s=self.k*15.,initial=initial,final=final,runtime_rpc_s=.01,
                               as_record=lambda:{'time_s':(k+1)*15.,'P_ref_kW':p,**final,'runtime_rpc_s':.01})


class RunnerCausalityTests(unittest.TestCase):
    def test_same_prefix_same_action_and_future_response(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            case=build_case(root/'case')
            trajectories=[]
            for name, profile in [('a',[(40,5),(40,5),(40,5)]),('b',[(40,5),(50,10),(40,5)])]:
                rpc=FakeRPC()
                with contextlib.redirect_stdout(io.StringIO()):
                    report=run_experiment(root/name,case=case,steps=3,reactive=CFG,
                        plant_factory=lambda **kw:ReactiveFakePlant(profile,**kw),proxy_factory=lambda *a,**kw:rpc)
                self.assertTrue(report['approved'])
                trajectories.append(pd.read_csv(root/name/'steps.csv'))
            a,b=trajectories
            np.testing.assert_allclose(a.P_ref_kW,[0.,0.,0.])
            np.testing.assert_allclose(b.P_ref_kW,[0.,0.,5.])
            for d in trajectories:
                self.assertTrue(pd.isna(d.decision_observation_time_s.iloc[0]))
                np.testing.assert_allclose(d.decision_observation_time_s.iloc[1:],[15.,30.])
                np.testing.assert_allclose(d.decision_net_kw.iloc[1:],d.P_load_avg_kW.iloc[:-1].to_numpy()-d.P_PV_avg_kW.iloc[:-1].to_numpy())


if __name__=='__main__':
    unittest.main()
