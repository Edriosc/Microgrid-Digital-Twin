"""SUP03 wiring tests with the existing FakeRPC/FakePlant; no real PLECS.
MPC/supervisor results are mocked here: SUP01 tests cover the real solver.
"""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments import run_experiment
from control_contract import ControlDecision
from test_experiments import FakeRPC, FakePlant, build_case


class RecordingPlant(FakePlant):
    """Record requested command; synthetic plant intentionally tracks zero.
    The tracking error is diagnostic, not an energy consistency failure.
    """
    def step(self, p):
        x = super().step(0.)
        row = x.as_record()
        row['P_ref_kW'] = p
        x.as_record = lambda: row
        return x


class FakeSupervisor:
    def __init__(self, c, fail_at=None):
        self.c = c
        self.fail_at = fail_at
        self.observations = []

    def decide(self, obs):
        k = self.c.k
        if k == self.fail_at:
            raise RuntimeError('simulated supervisor failure')
        self.observations.append(obs)
        if k and (obs.time_s != k*15 or obs.p_load_kw != 42 or obs.p_load_avg_kw != 40):
            raise AssertionError('Expected last measured electrical boundary')
        m = ControlDecision(0., 'mpc')
        r = ControlDecision(2. if k == 1 else 0., 'reactive')
        selected = 'reactive' if k == 1 else 'mpc'
        d = r if selected == 'reactive' else m
        reason = 'initial_zero' if k == 0 else 'expected_peak_reactive' if k == 1 else 'equal_references'
        count = int(k == 1)
        audit = dict(sup_boundary=k, sup_soc_pu=None if obs is None else obs.soc_pu,
            sup_peak_hist_kw=None if obs is None else obs.peak_kw, sup_selected=selected,
            sup_reason=reason, sup_reference_kw=d.p_ref_kw, sup_mpc_ref_kw=m.p_ref_kw,
            sup_reactive_ref_kw=r.p_ref_kw, sup_effective_s=count,
            sup_virtual_mpc_solves=2*count, sup_real_mpc_solves=int(k>0), sup_elapsed_s=.01)
        branches = [dict(boundary=k, scenario_index=1, branch=b, first_reference_kw=p,
                         pair_mpc_solves=2, peak_kw=peak)
                    for b,p,peak in [('MM',0.,40.),('RM',2.,38.)]] if count else []
        self.c.k += 1
        return SimpleNamespace(decision=d, mpc_candidate=m, reactive_candidate=r,
            selected=selected, decision_record=lambda:audit, scenario_records=lambda:branches)


class SupervisorPlecsTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.case = build_case(self.root/'case')
        path = self.case/'manifest.json'
        manifest = json.loads(path.read_text()); manifest['clean_sha256']='fake'
        path.write_text(json.dumps(manifest))
        self.rpc = FakeRPC()
        self.c = SimpleNamespace(k=0, history=pd.DataFrame({'load_kw':[40.], 'pv_kw':[5.]}))
        self.sup = FakeSupervisor(self.c)

    def execute(self, **kw):
        options = dict(case=self.case, steps=3, supervisor=True,
                       proxy_factory=lambda *a,**k:self.rpc, plant_factory=RecordingPlant)
        options.update(kw)
        with patch('mpc_control.load_controller',return_value=(self.c,dict(bess_model={},clean_sha256='fake'))), \
             patch('supervisor_plecs.load_supervisor',return_value=(self.sup,{'test':True})), \
             contextlib.redirect_stdout(io.StringIO()):
            return run_experiment(self.root/'run',**options)

    def test_supervisor_uses_measured_feedback_and_selected_command(self):
        report = self.execute()
        self.assertTrue(report['approved'])
        self.assertTrue(report['checks']['supervisor_rpc_alignment'])
        self.assertIsNone(self.sup.observations[0]); self.assertEqual(self.c.k,3)
        rows = pd.read_csv(self.root/'run'/'steps.csv')
        self.assertEqual(list(rows.P_ref_kW),[0.,2.,0.])
        self.assertEqual(list(rows.sup_selected),['mpc','reactive','mpc'])
        self.assertEqual(list(rows.sup_boundary),[0,1,2])
        self.assertEqual(report['supervisor']['scenario_pairs'],1)
        self.assertEqual(report['supervisor']['total_mpc_solves'],4)
        self.assertEqual(report['supervisor']['max_bess_tracking_error_kw'],2.)
        self.assertEqual(len(pd.read_csv(self.root/'run'/'supervisor_scenarios.csv')),2)
        self.assertEqual(len((self.root/'run'/'supervisor_decisions.jsonl').read_text().splitlines()),3)
        self.assertEqual(json.loads((self.root/'run'/'experiment.json').read_text())['policy'],'supervisor')
        self.assertFalse(self.rpc.loaded)

    def test_rpc_failure_preserves_pending_decision(self):
        with self.assertRaisesRegex(RuntimeError,'simulated timeout'):
            self.execute(plant_factory=lambda **kw:RecordingPlant(fail_at=1,**kw))
        out=self.root/'run'
        self.assertEqual(len(pd.read_csv(out/'steps.csv')),1)
        self.assertEqual(len((out/'supervisor_decisions.jsonl').read_text().splitlines()),2)
        self.assertEqual(len((out/'supervisor_scenarios.jsonl').read_text().splitlines()),2)
        self.assertEqual(json.loads((out/'status.json').read_text())['completed_steps'],1)
        self.assertTrue(self.rpc.loaded); self.assertFalse(self.rpc.closes)

    def test_solver_failure_stops_without_another_plant_step(self):
        self.sup.fail_at=1
        with self.assertRaisesRegex(RuntimeError,'simulated supervisor failure'):
            self.execute()
        out=self.root/'run'
        self.assertEqual(len(pd.read_csv(out/'steps.csv')),1)
        self.assertEqual(len((out/'supervisor_decisions.jsonl').read_text().splitlines()),1)
        self.assertFalse(self.rpc.closes)

    def test_incompatible_policies_and_threshold_rejected(self):
        for args in ({'mpc':True},{'threshold_kw':70.},{'p_ref_kw':1.}):
            with self.assertRaises(ValueError): self.execute(**args)
        self.assertEqual(self.rpc.loads,[])

    def test_provenance_failure_before_rpc(self):
        with patch('mpc_control.load_controller',return_value=(self.c,dict(bess_model={}))), \
             patch('supervisor_plecs.load_supervisor',side_effect=ValueError('invalid provenance')):
            with self.assertRaisesRegex(ValueError,'invalid provenance'):
                run_experiment(self.root/'run',case=self.case,steps=1,supervisor=True,
                               proxy_factory=lambda *a,**kw:self.rpc)
        self.assertEqual(self.rpc.loads,[])

if __name__=='__main__': unittest.main()
