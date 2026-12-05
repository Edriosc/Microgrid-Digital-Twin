"""Regression for DT08B fixed candidates and audited checkpoint migration."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from twin_campaign import migrate_v1, V1_HASHES, PROTOCOL, sha


class MigrationTests(unittest.TestCase):
    def fixture(self, out):
        sample=pd.DataFrame([dict(sample_id=1,first_mpc_kw=.0016613754625884,first_reactive_kw=0.)])
        sample.to_csv(out/'samples.csv',index=False)
        old=dict(version='DT08B-v1',scenario_seeds=[42],p=.5,n=2,source_hashes={k:sorted(v)[0] for k,v in V1_HASHES.items()})
        new=dict(old,version='DT08B-v2',first_action_protocol=PROTOCOL,source_hashes={k:'new' for k in V1_HASHES})
        (out/'config.json').write_text(json.dumps(old))
        dest=out/'cases'/'0001_s42';dest.mkdir(parents=True)
        f=[];e=[];d=[]
        for prob,n in ((0.,1),(.5,2),(1.,1)):
            base=dict(sample_id=1,scenario_seed=42,p_mpc=prob)
            for mode in ('pv_only','grid_relaxed'): e.append(dict(**base,mode=mode))
            for pair in range(1,n+1):
                d.append(dict(**base,pair_id=pair))
                for label,ref in (('mpc',sample.first_mpc_kw.iloc[0]),('reactive',0.)):
                    f.append(dict(**base,pair_id=pair,first_policy=label,first_reference_kw=ref))
        frames={'metrics.csv':pd.DataFrame(f),'evaluations.csv':pd.DataFrame(e),'paired_differences.csv':pd.DataFrame(d)}
        for name,frame in frames.items(): frame.to_csv(dest/name,index=False)
        self.marker(dest)
        return old,new,sample,dest

    def marker(self,dest):
        (dest/'complete.json').write_text(json.dumps(dict(files={p.name:sha(p) for p in dest.glob('*.csv')})))

    def test_preserve_checkpoint_and_original_config(self):
        with TemporaryDirectory() as tmp:
            out=Path(tmp);old,new,sample,dest=self.fixture(out)
            before={p.name:sha(p) for p in dest.iterdir()}
            migrate_v1(out,old,new,sample)
            self.assertEqual(before,{p.name:sha(p) for p in dest.iterdir()})
            self.assertEqual(json.loads((out/'config.json').read_text()),new)
            audit=json.loads((out/'migration_v1_to_v2.json').read_text())
            self.assertEqual(audit['original_config'],old)
            self.assertEqual(len(audit['legacy_checkpoints']),1)
            self.assertLess(audit['max_reference_difference_kw'],1e-7)

    def test_reject_changed_reference_even_with_valid_hash(self):
        with TemporaryDirectory() as tmp:
            out=Path(tmp);old,new,sample,dest=self.fixture(out)
            f=pd.read_csv(dest/'metrics.csv');f.loc[0,'first_reference_kw']=0.;f.to_csv(dest/'metrics.csv',index=False);self.marker(dest)
            with self.assertRaises(RuntimeError): migrate_v1(out,old,new,sample)
            self.assertEqual(json.loads((out/'config.json').read_text()),old)

    def test_reject_other_config_change(self):
        with TemporaryDirectory() as tmp:
            out=Path(tmp);old,new,sample,dest=self.fixture(out)
            with self.assertRaises(ValueError): migrate_v1(out,old,dict(new,n=3),sample)
            self.assertEqual(json.loads((out/'config.json').read_text()),old)


class RecordedFirstTests(unittest.TestCase):
    def setUp(self):
        import test_twin_monte_carlo as existing
        fixture=existing.MonteCarloTests();fixture.setUp()
        self.c,self.obs,self.profile=fixture.c,fixture.obs,fixture.profile

    def test_frozen_reference_and_no_initial_optimization(self):
        from twin_monte_carlo import evaluate_monte_carlo
        from twin_rollout import REACTIVE
        from reactive_control import decide
        ref=.0016613754625884
        r=decide(self.obs,REACTIVE).p_ref_kw
        history=self.c.history.copy(deep=True);k=self.c.k
        with patch.object(type(self.c),'decide',side_effect=AssertionError('Unexpected optimizer')):
            result=evaluate_monte_carlo(self.c,self.obs,self.profile,n=2,p=0.,recorded_first_refs=(ref,r))
        self.assertEqual(result.mpc_solves,0)
        for pair in result.pairs:
            self.assertEqual(pair.mpc.first_decision.p_ref_kw,ref)
            self.assertEqual(pair.reactive.first_decision.p_ref_kw,r)
            self.assertEqual(pair.mpc.intervals[0].mpc_audit['mpc_solver_path'],'recorded_DT08A_no_solve')
        pd.testing.assert_frame_equal(self.c.history,history);self.assertEqual(self.c.k,k)

    def test_future_mpc_history_and_solver_count(self):
        from twin_monte_carlo import evaluate_monte_carlo
        from twin_rollout import REACTIVE
        from reactive_control import decide
        from forecasting import STEP
        ref=.0016613754625884;r=decide(self.obs,REACTIVE).p_ref_kw
        result=evaluate_monte_carlo(self.c,self.obs,self.profile.iloc[:3],n=1,p=1.,recorded_first_refs=(ref,r))
        self.assertEqual(result.mpc_solves,4)
        for run in (result.pairs[0].mpc,result.pairs[0].reactive):
            audit=run.intervals[1].mpc_audit
            self.assertEqual(audit['mpc_history_last_utc'],(run.intervals[1].issue_utc-STEP).isoformat())
            self.assertEqual(audit['mpc_observed_load_avg_kw'],self.profile.load_kw.iloc[0])

if __name__=='__main__': unittest.main()
