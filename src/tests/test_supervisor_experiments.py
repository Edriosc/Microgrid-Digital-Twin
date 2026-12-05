"""SUP-02 tests. Synthetic profiles, actual SUP-01 and MPC, no PLECS or holdout."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from forecasting import STEP, SIGNALS
from mpc_control import HISTORY
from supervisor_experiments import (POLICIES, SOC0, day_inputs, dates_for_day,
    simulate_episode, execute_policy, aggregate, read_json, run_campaign)
from test_supervisor import fixture, library


def synthetic(day='2018-01-01', *, late_spike=False):
    start, idx = dates_for_day(day)
    c, _ = fixture(day=day, k=0)
    history = pd.DataFrame(np.tile([40.,0.],(HISTORY,1)),
        index=pd.date_range(start-HISTORY*STEP,periods=HISTORY,freq=STEP),columns=SIGNALS)
    actual = pd.DataFrame(np.tile([40.,0.],(len(idx),1)),index=idx,columns=SIGNALS)
    if late_spike:
        actual.iloc[-2:,0] = [105.,112.]
    else:
        actual.iloc[12:14,0] = [110.,100.]
        actual.iloc[40:42,:] = [[10.,30.],[10.,30.]]
    lib = library(start,count=0 if day=='2018-01-01' else 2)
    return history, actual, c.forecaster, lib


class SupervisorExperimentTests(unittest.TestCase):
    def test_dst_and_complete_data_gate(self):
        for day,n in [('2018-03-11',92),('2018-11-04',100),('2018-01-01',96)]:
            h,a,f,lib = synthetic(day)
            _,hist,actual = day_inputs(pd.concat([h,a]),day)
            self.assertEqual(len(hist),HISTORY)
            self.assertEqual(len(actual),n)
            rows,branches,m = simulate_episode(day,hist,actual,f,lib,'baseline')
            self.assertEqual(len(rows),n); self.assertTrue(branches.empty)
            self.assertAlmostEqual(m['duration_h'],n*.25)
            self.assertEqual(rows.stop_s.iloc[-1],n*15.)
            self.assertEqual(m['soc_final_pu'],SOC0)
            with self.assertRaises(ValueError): day_inputs(pd.concat([h,a.iloc[:-1]]),day)
        with self.assertRaises(ValueError): dates_for_day('2019-01-01')

    def test_four_policies_same_realization_and_energy_balance(self):
        day='2018-01-01'; h,a,f,lib=synthetic(day)
        results={}
        for policy in POLICIES:
            steps,branches,m=simulate_episode(day,h,a,f,lib,policy)
            results[policy]=steps,m
            self.assertEqual(len(steps),96)
            np.testing.assert_allclose(steps[list(SIGNALS)],a)
            np.testing.assert_allclose(steps.pcc_kw,steps.load_kw-steps.pv_kw-steps.bess_kw)
            np.testing.assert_allclose(steps.soc_before.iloc[1:],steps.soc_after.iloc[:-1],atol=0,rtol=0)
            self.assertEqual(steps.soc_before.iloc[0],SOC0)
            self.assertEqual(steps.peak_before_kw.iloc[0],0.)
            self.assertEqual(steps.p_ref_kw.iloc[0],0.)
            self.assertAlmostEqual(m['balance_residual_kwh'],0.,places=7)
            self.assertAlmostEqual(m['peak_kw'],max(0.,steps.pcc_kw.max()))
            self.assertAlmostEqual(m['import_kwh'],steps.pcc_kw.clip(lower=0).sum()*.25)
            self.assertAlmostEqual(m['exceedance_kwh'],(steps.pcc_kw-80.).clip(lower=0).sum()*.25)
            self.assertAlmostEqual(m['throughput_kwh'],steps.bess_kw.abs().sum()*.25)
            self.assertAlmostEqual(m['soc_final_pu'],steps.soc_after.iloc[-1])
            self.assertTrue(branches.empty) # first day has no completed donors
            np.testing.assert_allclose(steps.decision_load_kw.iloc[1:],steps.load_kw.iloc[:-1])
        sup,sm=results['supervisor']; mpc,mm=results['mpc']
        np.testing.assert_allclose(sup.p_ref_kw,mpc.p_ref_kw,atol=1e-9,rtol=0)
        self.assertEqual(sm['selected_reactive_count'],0)
        self.assertGreater(sm['fallback_count'],0)
        self.assertEqual(sm['total_mpc_solves'],95)
        self.assertEqual(mm['total_mpc_solves'],95)
        daily,comp,summary=aggregate([m for _,m in results.values()])
        self.assertEqual(len(daily),4); self.assertEqual(len(comp),1); self.assertEqual(len(summary),4)
        self.assertAlmostEqual(comp.sup_minus_mpc_peak_kw.iloc[0],0.,places=7)

    def test_real_future_change_does_not_change_current_decision(self):
        day='2018-01-01'; h,a,f,lib=synthetic(day)
        changed=a.copy(); changed.iloc[75:,0]=180.
        for policy in ('reactive','supervisor'):
            x,_,_=simulate_episode(day,h,a,f,lib,policy)
            y,_,_=simulate_episode(day,h,changed,f,lib,policy)
            # Boundary 75 can only see the completed interval 74.
            np.testing.assert_allclose(x.p_ref_kw.iloc[:76],y.p_ref_kw.iloc[:76],atol=1e-9,rtol=0)
            np.testing.assert_allclose(x.soc_before.iloc[:76],y.soc_before.iloc[:76],atol=1e-9,rtol=0)
            self.assertNotEqual(x.pcc_kw.iloc[75],y.pcc_kw.iloc[75])

    def test_multiscenario_on_own_trajectory(self):
        day='2018-02-01';h,a,f,lib=synthetic(day,late_spike=True)
        steps,branches,m=simulate_episode(day,h,a,f,lib,'supervisor')
        self.assertGreater(m['evaluated_count'],0)
        self.assertEqual(len(branches),2*m['scenario_count'])
        self.assertEqual(m['total_mpc_solves'],95+m['virtual_mpc_solves'])
        self.assertEqual(m['selected_reactive_count']+m['selected_mpc_count'],96)
        for k,g in branches.groupby('boundary'):
            row=steps.iloc[k]; w=g.pivot(index='scenario_index',columns='branch',values='peak_kw')
            self.assertAlmostEqual(w.MM.mean(),row.sup_q_mpc_kw,places=7)
            self.assertAlmostEqual(w.RM.mean(),row.sup_q_reactive_kw,places=7)
            self.assertEqual(row.sup_selected,'reactive' if (w.MM-w.RM).mean()>1e-7 else 'mpc')
            self.assertAlmostEqual(row.sup_soc_pu,row.soc_before)
            self.assertAlmostEqual(row.sup_peak_hist_kw,row.peak_before_kw)
            np.testing.assert_allclose(g[g.branch=='MM'].first_reference_kw,row.sup_mpc_ref_kw,atol=1e-9,rtol=0)
            np.testing.assert_allclose(g[g.branch=='RM'].first_reference_kw,row.sup_reactive_ref_kw,atol=1e-9,rtol=0)

    def test_resume_and_corruption(self):
        day='2018-01-01';h,a,f,lib=synthetic(day)
        with tempfile.TemporaryDirectory() as t:
            dest=Path(t)/'baseline'
            m=execute_policy(dest,day,h,a,f,lib,'baseline',resume=False)
            self.assertEqual(read_json(dest/'status.json')['status'],'approved')
            self.assertEqual(len((dest/'steps.jsonl').read_text().splitlines()),96)
            with patch('supervisor_experiments.simulate_episode',side_effect=AssertionError('must reuse')):
                self.assertEqual(m,execute_policy(dest,day,h,a,f,lib,'baseline',resume=True))
            with (dest/'steps.csv').open('a') as fp: fp.write('bad\n')
            with self.assertRaisesRegex(ValueError,'Corrupt checkpoint'):
                execute_policy(dest,day,h,a,f,lib,'baseline',resume=True)

    def test_failed_policy_keeps_partial_and_restarts(self):
        day='2018-01-01';h,a,f,lib=synthetic(day)
        from digital_twin import EnergyTwin
        original=EnergyTwin.step
        calls=0
        def failing(self,*args,**kwargs):
            nonlocal calls
            calls+=1
            if calls==4: raise RuntimeError('synthetic failure')
            return original(self,*args,**kwargs)
        with tempfile.TemporaryDirectory() as t:
            dest=Path(t)/'baseline'
            with patch.object(EnergyTwin,'step',failing):
                with self.assertRaisesRegex(RuntimeError,'boundary=3'):
                    execute_policy(dest,day,h,a,f,lib,'baseline',resume=False)
            status=read_json(dest/'status.json')
            self.assertEqual(status['status'],'failed');self.assertEqual(status['completed_intervals'],3)
            self.assertFalse((dest/'complete.json').exists())
            self.assertEqual(len((dest/'steps.jsonl').read_text().splitlines()),3)
            m=execute_policy(dest,day,h,a,f,lib,'baseline',resume=True)
            self.assertEqual(m['intervals'],96)
            self.assertTrue((Path(t)/'baseline.incomplete_001'/'steps.jsonl').exists())

    def test_incomplete_aggregation_and_invalid_policy(self):
        day='2018-01-01';h,a,f,lib=synthetic(day)
        with self.assertRaises(ValueError):simulate_episode(day,h,a,f,lib,'unknown')
        with self.assertRaises(ValueError):simulate_episode(day,h,a.iloc[:-1],f,lib,'baseline')
        _,_,m=simulate_episode(day,h,a,f,lib,'baseline')
        with self.assertRaises(ValueError):aggregate([m])
        with self.assertRaises(ValueError):aggregate([m,m])


if __name__=='__main__':unittest.main()
