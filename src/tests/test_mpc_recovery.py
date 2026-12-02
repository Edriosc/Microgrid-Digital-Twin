"""Regression and forced status-8 paths, without depending on a SciPy bug."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import numpy as np
from scipy.optimize import OptimizeResult, minimize
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from mpc import MPCWeights, MPCError, solve_mpc

# Causal daily_adaptive forecast reconstructed from the repository at
# 2018-02-01 20:30 UTC (46 leads to local midnight), no future actual inputs.
D = np.array([43.34487,43.6436285,50.294822331000006,52.61896000533,48.9725148384467,52.988927799575,67.94061011530411,58.05794564808687,64.36329306962436,63.27798784732753,64.70734406041835,68.75065606075046,82.6041999920796,78.83623518028523,81.92500540592755,88.59374006950603,88.39765525885909,89.05595472730211,91.08783079033304,90.45946514803656,93.16802963968175,92.83868693642982,89.24259117754099,88.35588855499044,86.1817178509666,87.15121093232716,87.88149320572684,89.23368403680126,86.2178971364913,84.63224091731917,81.03881882217917,75.7857296279792,76.87406772626336,75.97192338275785,76.51038297761212,61.522529227950415,60.962441394208554,61.28719547160027,61.62786436794061,61.12551806894678,59.899223792038775,59.26204612957358,58.63404718236569,55.06428668427291,54.279822118558876,54.64170882668299])
W = MPCWeights(10.,.1)

class RecoveryTests(unittest.TestCase):
    def check(self,p):
        self.assertAlmostEqual(p.peak_kw,78.85786587394672,places=3)
        self.assertAlmostEqual(p.objective,.9871141741294814,places=5)
        self.assertAlmostEqual(p.p_ref_kw,0.,places=5)
        self.assertLessEqual(p.max_constraint_violation,1e-7)
        self.assertGreaterEqual(min(p.soc_pu),.201-1e-7)
        np.testing.assert_allclose(p.pcc_kw,D-p.power_kw,atol=1e-10)

    def test_real_regression(self):
        self.check(solve_mpc(D,.6,68.331,W))

    def test_certify_status8(self):
        # Analytic feasible optimizer, independent of installed SLSQP version.
        u=(1/80+60/80**2)/(2/80**2+2/50**2)
        w=u+.0006098708061170931*u*u
        candidate=np.array([w/50,(110-u)/80])
        def fake(fun,x0,**kw):
            return OptimizeResult(x=candidate,fun=fun(candidate),success=False,status=8,nit=1,message='forced status 8')
        with patch('mpc.minimize',side_effect=fake) as mock:
            p=solve_mpc([110.],.6,0.,MPCWeights(1.,1.))
        self.assertAlmostEqual(p.p_ref_kw,u,places=8)
        self.assertEqual(p.solver_recovery,'status8_certified')
        self.assertLessEqual(p.recovery_gap,1e-6)
        self.assertEqual(mock.call_count,1)

    def test_reject_suboptimal_feasible_and_retry(self):
        calls=[]
        def fake(fun,x0,**kw):
            calls.append(1)
            if len(calls)==1:
                return OptimizeResult(x=x0.copy(),fun=fun(x0),success=False,status=8,nit=1,message='forced suboptimal feasible point')
            return minimize(fun,x0,**kw)
        with patch('mpc.minimize',side_effect=fake):
            p=solve_mpc(D,.6,68.331,W)
        self.check(p)
        self.assertEqual(len(calls),2)
        self.assertEqual(p.solver_recovery,'equivalent_peak_certified')
        self.assertLessEqual(p.recovery_gap,1e-6)

    def test_no_acceptance_without_certificate(self):
        def fake(fun,x0,**kw):
            return OptimizeResult(x=x0.copy(),fun=fun(x0),success=False,status=8,nit=1,message='forced suboptimal feasible point')
        with patch('mpc.minimize',side_effect=fake), patch('mpc.linprog',return_value=OptimizeResult(success=False)):
            with self.assertRaises(MPCError): solve_mpc(D,.6,68.331,W)

    def test_iteration_limit_recovers(self):
        p=solve_mpc(D,.6,68.331,W,maxiter=1)
        self.check(p)
        self.assertEqual(p.initial_solver_status,9)
        self.assertLessEqual(p.recovery_gap,1e-6)

if __name__=='__main__': unittest.main()
