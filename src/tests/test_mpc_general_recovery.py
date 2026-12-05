"""Exact zero solution and recovery regardless of SLSQP termination code."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import numpy as np
from scipy.optimize import OptimizeResult
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from mpc import MPCWeights, MPCError, solve_mpc
from test_mpc_lp_recovery import D2

# 2018-11-16 04:00 UTC: last load 81.985, prior-day corresponding
# last load 79.696; all PV values and correction zero. Causal forecast.
D3=np.array([75.575,74.22,72.035,71.952,70.823,59.285,58.98,64.751,59.346,57.708,55.224,56.027,51.313,46.987,44.252,44.682])+(.97**np.arange(1,17))*(81.985-79.696)
class GeneralRecoveryTests(unittest.TestCase):
    def test_november_regression_analytic(self):
        for s in (.201,.201+1e-12,.201-1e-12,.6):
            with patch('mpc.minimize',side_effect=AssertionError('No solver necessary')):
                p=solve_mpc(D3,s,94.4374963855,MPCWeights(1,.1))
            self.assertEqual(p.solver_path,'analytic_zero')
            self.assertEqual(p.solver_recovery,'none')
            np.testing.assert_array_equal(p.power_kw,0.)
            np.testing.assert_array_equal(p.soc_pu,s)
            self.assertAlmostEqual(p.objective,94.4374963855/80,places=12)
    def test_no_energy_no_charge_high_peak(self):
        with patch('mpc.minimize',side_effect=AssertionError('No solver necessary')):
            p=solve_mpc([140,130,120],.201,0,MPCWeights(10,.1))
        self.assertEqual(p.solver_path,'analytic_zero')
        self.assertEqual(p.peak_kw,140.)
        np.testing.assert_array_equal(p.power_kw,0.)
    def test_future_pv_not_blocked_at_min_soc(self):
        p=solve_mpc([-30,-30,130,130],.201,0,MPCWeights(1,.1))
        self.assertLess(p.p_ref_kw,0.)
        self.assertGreater(p.power_kw[-1],0.)
        self.assertNotEqual(p.solver_path,'analytic_zero')
    def test_status4_and_other_statuses_lp(self):
        w=MPCWeights(1,10)
        ref=solve_mpc(D2,.6,68.331,w)
        for status in (4,5,6,7,9):
            def fake(fun,x0,**kw):
                return OptimizeResult(x=x0.copy(),fun=fun(x0),success=False,status=status,nit=1,message='forced numerical failure')
            with patch('mpc.minimize',side_effect=fake):
                p=solve_mpc(D2,.6,68.331,w)
            self.assertEqual(p.initial_solver_status,status)
            self.assertEqual(p.solver_recovery,'lp_outer_certified')
            self.assertLessEqual(p.recovery_gap,1e-6)
            self.assertAlmostEqual(p.objective,ref.objective,delta=1.2e-6)
    def test_status4_certified(self):
        u=(1/80+60/80**2)/(2/80**2+2/50**2)
        x=np.array([(u+.0006098708061170931*u*u)/50,(110-u)/80])
        def fake(fun,x0,**kw):
            return OptimizeResult(x=x,fun=fun(x),success=False,status=4,nit=1,message='forced status4')
        with patch('mpc.minimize',side_effect=fake):
            p=solve_mpc([110],.6,0,MPCWeights(1,1))
        self.assertEqual(p.solver_recovery,'other_status_certified')
        self.assertLessEqual(p.recovery_gap,1e-6)
if __name__=='__main__': unittest.main()
