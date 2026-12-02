"""Independent LP recovery of the weighted convex MPC, incl. real regression."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import numpy as np
from scipy.optimize import OptimizeResult
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from mpc import MPCWeights, solve_mpc
from test_mpc_recovery import D, W

# Daily-adaptive causal forecast issued at 2018-02-01 19:45 UTC,
# reconstructed from completed measurements (no 2019 values).
D2=np.array([39.86154000000001,42.50486280000001,43.29518650600001,44.68271983772,44.91666266606741,51.50720651145129,53.7745350061907,50.07482432398047,54.04124357911875,68.9459551979657,59.01911526488739,65.28287384474396,64.15837528380256,65.55075849079331,69.5591571996789,83.37970021557308,79.58051164512084,82.63971111254081,89.28041396242855,89.05773145032592,89.69077092197705,91.69863598211414,91.04742665354546,93.7342395272533,93.38416790415164,89.7683019290986,88.8627287177107,86.67053247648079,87.62279461666063,88.33659386233242,89.6730063530586,86.64210574146934,85.04196328611752,81.43464793990597,76.16822643436728,77.24376336005551,76.32932124328833,76.85596061946107,61.856740103136204,61.28571645509777,61.599944646545495,61.930477920590725,61.41836785120485,60.18266439975969,59.53641596928969,58.89966945659674,55.32147030230986,54.5288625390046,54.88288883747973])

class LPRecoveryTests(unittest.TestCase):
    def check_recovery(self,d,soc,peak,weights):
        ref=solve_mpc(d,soc,peak,weights)
        calls=[]
        def fake(fun,x0,**kw):
            calls.append(1)
            # First SLSQP fails; second reports success despite suboptimal dispatch.
            return OptimizeResult(x=x0.copy(),fun=fun(x0),success=len(calls)>1,
                                  status=8 if len(calls)==1 else 0,nit=1,message='forced')
        with patch('mpc.minimize',side_effect=fake):
            p=solve_mpc(d,soc,peak,weights)
        self.assertEqual(len(calls),2)
        self.assertEqual(p.solver_recovery,'lp_outer_certified')
        self.assertLessEqual(p.recovery_gap,1e-6)
        self.assertLessEqual(p.max_constraint_violation,1e-7)
        self.assertAlmostEqual(p.objective,ref.objective,delta=1.2e-6)
        np.testing.assert_allclose(p.pcc_kw,np.array(d)-p.power_kw,atol=1e-10)
        self.assertGreaterEqual(min(p.soc_pu),.201-1e-7)
        self.assertLessEqual(max(p.soc_pu),.899+1e-7)
        return p
    def test_second_real_regression(self):
        self.check_recovery(D2,.6,68.331,MPCWeights(1.,10.))
    def test_first_real_regression_lp(self):
        self.check_recovery(D,.6,68.331,W)
    def test_pv_charging_and_energy_constraints(self):
        self.check_recovery([-40.,-40.,130.,130.,130.,130.],.25,0.,MPCWeights(10.,.1))
    def test_long_horizon_high_effort(self):
        d=80+35*np.sin(np.arange(96)*.11)
        self.check_recovery(d,.6,0.,MPCWeights(1.,10.))
