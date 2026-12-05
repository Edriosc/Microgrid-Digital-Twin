import sys
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bess_model import BessModel
from mpc import MPCWeights, MPCError, solve_mpc, horizon_until_midnight, _g, _phi


class MPCTests(unittest.TestCase):
    def setUp(self):
        self.b=BessModel()
        self.weights=MPCWeights(1.,.1) # synthetic, not calibrated

    def check_plan(self, d, s, hist, plan):
        d=np.asarray(d); b=self.b; u=plan.power_kw
        np.testing.assert_allclose(plan.pcc_kw,d-u,atol=1e-10)
        np.testing.assert_allclose(plan.internal_kw,_g(u,b.loss_coeff_kw_inv),atol=1e-10)
        np.testing.assert_allclose(np.diff(plan.soc_pu),-b.dt_h/b.capacity_kwh*plan.internal_kw,atol=1e-10)
        self.assertEqual(plan.soc_pu[0],s)
        self.assertAlmostEqual(plan.peak_kw,max(hist,0,float(max(d-u))))
        self.assertAlmostEqual(plan.objective,plan.peak_term+plan.excess_term+plan.effort_term)
        self.assertTrue(np.all(u>=-np.minimum(b.power_max_kw,np.maximum(0,-d))-1e-8))
        self.assertTrue(np.all(u<=b.power_max_kw+1e-8))
        self.assertGreaterEqual(min(plan.soc_pu),min(s,b.soc_min)-1e-7)
        self.assertLessEqual(max(plan.soc_pu),max(s,b.soc_max)+1e-7)
        self.assertAlmostEqual(plan.p_ref_kw,b.limit_reference(plan.p_ref_kw,s),places=8)
        self.assertAlmostEqual(plan.loss_kwh,b.dt_h*b.loss_coeff_kw_inv*np.sum(u*u))
        self.assertAlmostEqual(plan.throughput_kwh,b.dt_h*np.sum(abs(u)))
        self.assertLessEqual(plan.max_constraint_violation,1e-7)

    def test_transform_roundtrip(self):
        u=np.linspace(-50,50,101);a=self.b.loss_coeff_kw_inv
        np.testing.assert_allclose(_phi(_g(u,a),a),u,atol=1e-12)
        np.testing.assert_allclose(_phi(_g(u,0),0),u,atol=1e-12)

    def test_one_step_analytic_weighted(self):
        # With d=110, q_e=1 and r=1, optimum lies in u<30 (active excess).
        # dJ/du=-1/80-2*(30-u)/80^2+2*u/50^2=0.
        expected=(1/80+60/80**2)/(2/80**2+2/50**2)
        p=solve_mpc([110],.6,0,MPCWeights(1,1))
        self.assertAlmostEqual(p.p_ref_kw,expected,places=4)
        self.check_plan([110],.6,0,p)

    def test_constant_peak_energy_limited(self):
        d=np.full(8,110.);s=.6;b=self.b
        internal=(s-b.soc_min)*b.capacity_kwh/(8*b.dt_h)
        expected=float(_phi(internal,b.loss_coeff_kw_inv))
        p=solve_mpc(d,s,0,MPCWeights(0,0))
        np.testing.assert_allclose(p.power_kw,expected,atol=1e-5)
        self.assertAlmostEqual(p.soc_pu[-1],b.soc_min,places=7)
        self.check_plan(d,s,0,p)

    def test_historical_peak_prevents_false_reduction(self):
        p=solve_mpc([90,110],.6,120,MPCWeights(0,1))
        np.testing.assert_allclose(p.power_kw,0,atol=1e-7)
        self.assertEqual(p.peak_kw,120.)
        self.check_plan([90,110],.6,120,p)

    def test_excess_keeps_incentive_after_peak(self):
        p=solve_mpc([100,110],.6,130,MPCWeights(10,.1))
        self.assertGreater(p.p_ref_kw,0)
        self.assertEqual(p.peak_kw,130.)
        self.check_plan([100,110],.6,130,p)

    def test_pv_recharge_before_peak(self):
        d=[-30.,-30.,110.,110.]
        p=solve_mpc(d,.201,0,self.weights)
        self.assertLess(p.p_ref_kw,-1)
        self.assertGreater(p.power_kw[-1],1)
        self.check_plan(d,.201,0,p)

    def test_no_grid_charge(self):
        d=[10.,20.,120.,130.];p=solve_mpc(d,.201,0,self.weights)
        np.testing.assert_allclose(p.power_kw,0,atol=1e-7)
        self.check_plan(d,.201,0,p)

    def test_marginal_state_below_operational(self):
        d=[110.,120.];s=.20095
        p=solve_mpc(d,s,0,self.weights)
        self.assertEqual(p.effective_soc_min,s)
        self.assertEqual(p.p_ref_kw,0.)
        self.check_plan(d,s,0,p)
        d=[-20.,120.];p=solve_mpc(d,s,0,self.weights)
        self.assertLess(p.p_ref_kw,0)
        self.check_plan(d,s,0,p)

    def test_marginal_state_above_operational(self):
        d=[-30.,120.];s=.89905
        p=solve_mpc(d,s,0,self.weights)
        self.assertGreaterEqual(p.p_ref_kw,0.)
        self.assertEqual(p.effective_soc_max,s)
        self.check_plan(d,s,0,p)

    def test_dst_and_horizon(self):
        tz='America/Los_Angeles'
        for day,n in [('2018-01-15',96),('2018-03-11',92),('2018-11-04',96)]:
            self.assertEqual(horizon_until_midnight(pd.Timestamp(day,tz=tz),96),n)
        self.assertEqual(horizon_until_midnight(pd.Timestamp('2018-11-04 01:00:00-07:00'),96),96)
        self.assertEqual(horizon_until_midnight(pd.Timestamp('2018-11-04 01:00:00-08:00'),96),92)
        self.assertEqual(horizon_until_midnight(pd.Timestamp('2018-12-05 21:00',tz=tz),24),12)
        self.assertEqual(horizon_until_midnight(pd.Timestamp('2018-12-05 23:45',tz=tz),96),1)
        with self.assertRaises(ValueError): horizon_until_midnight(pd.Timestamp('2018-01-01'),24)

    def test_three_horizons(self):
        for H in (24,48,96):
            t=np.arange(H)/H
            d=50+65*np.exp(-((t-.7)/.15)**2)-65*np.exp(-((t-.25)/.1)**2)
            p=solve_mpc(d,.6,0,self.weights)
            self.check_plan(d,.6,0,p)
            self.assertLess(p.peak_kw,np.max(d))

    def test_zero_dispatch_and_export(self):
        d=[-20.,-5.];p=solve_mpc(d,.6,0,self.weights)
        np.testing.assert_allclose(p.power_kw,0,atol=1e-7)
        self.assertEqual(p.peak_kw,0.)
        self.check_plan(d,.6,0,p)

    def test_invalid_inputs(self):
        for d,s,h in [([], .6,0),([np.nan],.6,0),([1],.19,0),([1],.91,0),([1],.6,-1),([1]*97,.6,0)]:
            with self.assertRaises(ValueError): solve_mpc(d,s,h,self.weights)
        with self.assertRaises(ValueError): MPCWeights(-1,1)
        with self.assertRaises(ValueError): MPCWeights(1,np.nan)

    def test_solver_failure_is_explicit(self):
        from scipy.optimize import OptimizeResult
        with patch('mpc.linprog',return_value=OptimizeResult(success=False)):
            with self.assertRaises(MPCError): solve_mpc([100,120],.6,0,self.weights,maxiter=1)

if __name__=='__main__': unittest.main()
