"""DT-07 analytical, independent LP and saved-output audit tests."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
from scipy.optimize import linprog

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bess_model import BessModel
from digital_twin import EnergyTwin, TwinState
from forecasting import SIGNALS, STEP
from twin_oracle import solve_oracle, analyze_case, MODES


def profile(net):
    d=np.asarray(net,dtype=float)
    return pd.DataFrame(dict(load_kw=np.maximum(d,0.),pv_kw=np.maximum(-d,0.)),
        index=pd.date_range('2018-02-01T23:30:00Z',periods=len(d),freq=STEP))


def lp_feasible(twin,state,trajectory,first_kw,mode,z):
    """Independent linear feasibility test at fixed peak (internal power)."""
    b=twin.model; a=b.loss_coeff_kw_inv
    values=trajectory[list(SIGNALS)].to_numpy()
    first=twin.step(state,first_kw,*values[0]); s=first.after.soc_pu
    if first.after.peak_kw>z+1e-10: return False
    d=values[1:,0]-values[1:,1]; h=len(d)
    if not h: return True
    if not b.soc_min<=s<=b.soc_max:
        raise ValueError('LP cross-check restricted to operational initial SOC')
    low=np.maximum(d-z,-b.power_max_kw)
    if mode=='pv_only': low=np.maximum(low,-np.maximum(-d,0.))
    if (low>b.power_max_kw).any(): return False
    g=lambda u:u+a*u*u
    A=np.tril(np.ones((h,h)))
    rhs=np.r_[np.full(h,(s-b.soc_min)*b.capacity_kwh/b.dt_h),
              np.full(h,(b.soc_max-s)*b.capacity_kwh/b.dt_h)]
    sol=linprog(np.zeros(h),A_ub=np.vstack((A,-A)),b_ub=rhs,
        bounds=[(g(u),g(b.power_max_kw)) for u in low],method='highs',
        options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
    if sol.status not in (0,2): raise RuntimeError(sol.message)
    return sol.success


class OracleTests(unittest.TestCase):
    def setUp(self): self.twin=EnergyTwin()

    def test_single_interval_fixed_first_and_history(self):
        for z,u,expected in [(70.,10.,90.),(120.,10.,120.)]:
            r=solve_oracle(self.twin,TwinState(.6,z),profile([100]),u)
            self.assertAlmostEqual(r.peak_kw,expected)
            self.assertEqual(r.steps[0].bess_kw,u)
            self.assertEqual(r.lower_kw,r.upper_kw)

    def test_immediate_peak_prefers_discharge(self):
        state=TwinState(.6,0.)
        m=solve_oracle(self.twin,state,profile([130,60]),20.)
        r=solve_oracle(self.twin,state,profile([130,60]),0.)
        self.assertAlmostEqual(m.peak_kw,110.)
        self.assertAlmostEqual(r.peak_kw,130.)

    def test_future_peak_prefers_reserving_energy(self):
        state=TwinState(.25,0.)
        m=solve_oracle(self.twin,state,profile([60,145]),10.)
        r=solve_oracle(self.twin,state,profile([60,145]),0.)
        self.assertGreater(m.lower_kw,r.upper_kw+1.)

    def test_grid_relaxation_and_fixed_first_exemption(self):
        s=TwinState(.201,0.)
        t=profile([10,10,120])
        strict=solve_oracle(self.twin,s,t,-5.,mode='pv_only')
        relaxed=solve_oracle(self.twin,s,t,-5.,mode='grid_relaxed')
        self.assertEqual(strict.steps[0].grid_charge_kw,5.)
        self.assertEqual(strict.steps[0],relaxed.steps[0])
        self.assertTrue(all(r.grid_charge_kw<=1e-9 for r in strict.steps[1:]))
        self.assertLess(relaxed.upper_kw,strict.lower_kw-1.)

    def test_pv_recharge_and_operational_margins(self):
        for soc in (.2,.20097,.8991,.9):
            for mode in MODES:
                s=TwinState(soc,0.)
                sol=solve_oracle(self.twin,s,profile([10,-50,120,-50,80]),0.,mode=mode)
                self.assertGreaterEqual(sol.peak_kw,sol.lower_kw-1e-8)
                self.assertLessEqual(sol.peak_kw,sol.upper_kw+1e-8)
                for step in sol.steps:
                    self.assertGreaterEqual(step.after.soc_pu,min(step.before.soc_pu,.201)-1e-12)
                    self.assertLessEqual(step.after.soc_pu,max(step.before.soc_pu,.899)+1e-12)
                self.assertAlmostEqual(self.twin.metrics(sol.steps)['balance_residual_kwh'],0.)

    def test_against_independent_linear_feasibility(self):
        rng=np.random.default_rng(19)
        for _ in range(30):
            s=TwinState(float(rng.uniform(.22,.88)),float(rng.uniform(0,100)))
            t=profile(rng.uniform(-40,140,size=12))
            lo,hi=self.twin.model.power_bounds(s.soc_pu)
            u=float(rng.uniform(lo,hi))
            for mode in MODES:
                r=solve_oracle(self.twin,s,t,u,mode=mode)
                self.assertLessEqual(r.upper_kw-r.lower_kw,1.1e-7)
                self.assertTrue(lp_feasible(self.twin,s,t,u,mode,r.upper_kw+1e-6))
                self.assertFalse(lp_feasible(self.twin,s,t,u,mode,r.lower_kw-1e-6))

    def test_equal_initial_actions(self):
        t=profile([85,110,140,60,-20]); s=TwinState(.6,80.)
        for mode in MODES:
            a=solve_oracle(self.twin,s,t,5.,mode=mode)
            b=solve_oracle(self.twin,s,t,5.,mode=mode)
            self.assertEqual(a,b)

    def test_invalid_inputs(self):
        s=TwinState(.6,0.)
        for t,u,mode in [(profile([]),0.,'pv_only'),(profile([1,2]).iloc[[1,0]],0.,'pv_only'),
                         (profile([1]),100.,'pv_only'),(profile([1]),0.,'unknown')]:
            with self.assertRaises(ValueError): solve_oracle(self.twin,s,t,u,mode=mode)

    def test_saved_case_and_tampering(self):
        t=profile([100,120,60]); s=TwinState(.6,80.)
        with tempfile.TemporaryDirectory() as tmp:
            case=Path(tmp); rows=[]; metrics=[]
            first={'mpc':10.,'reactive':0.}
            for policy,u in first.items():
                state=s; steps=[]
                for j,(issue,values) in enumerate(t.iterrows()):
                    r=self.twin.step(state,u if j==0 else 0.,values.load_kw,values.pv_kw)
                    rows.append(dict(pair_id=1,first_policy=policy,selected_policy=policy if j==0 else 'reactive',issue_utc=issue,
                        p_ref_kw=r.requested_kw,bess_kw=r.bess_kw,load_kw=r.load_kw,pv_kw=r.pv_kw,pcc_kw=r.pcc_kw,
                        loss_kw=r.loss_kw,soc_before=state.soc_pu,soc_after=r.after.soc_pu,
                        peak_before_kw=state.peak_kw,peak_after_kw=r.after.peak_kw))
                    steps.append(r); state=r.after
                metrics.append(dict(pair_id=1,first_policy=policy,**self.twin.metrics(steps)))
            t.to_csv(case/'virtual_trajectory.csv')
            pd.DataFrame(rows).to_csv(case/'rollouts.csv',index=False)
            pd.DataFrame(metrics).to_csv(case/'metrics.csv',index=False)
            (case/'metadata.json').write_text(json.dumps(dict(sampling_mode='chronological_2018_development',
                issue_utc=t.index[0].isoformat(),episode_start_utc='2018-02-01T08:00:00Z',boundary=62,
                horizon_intervals=3,donor_window_end_utc='2018-01-29T08:00:00Z',n_pairs=1,seed=42,p_mpc=.5,
                first_mpc_kw=10.,first_reactive_kw=0.)))
            summary,cert,frames,audit=analyze_case(case)
            self.assertEqual(len(summary),2); self.assertEqual(len(cert),4)
            self.assertEqual(len(frames),12); self.assertEqual(len(audit),2)
            self.assertTrue((summary.comparable_pairs==1).all())
            rows[0]['pcc_kw']+=1
            pd.DataFrame(rows).to_csv(case/'rollouts.csv',index=False)
            with self.assertRaisesRegex(ValueError,'transition'): analyze_case(case)

if __name__=='__main__': unittest.main()
