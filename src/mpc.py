"""Nominal weighted convex MPC (MPC-02a). No PLECS or future actuals.

Inputs: nominal net-load forecast in kW, measured SOC in pu, peak already
reached today in kW. AC BESS power is positive for discharge. A single
continuous convex problem in transformed internal power is solved with
SciPy SLSQP and analytical derivatives. Numerical failures have audited recovery
with convex LP outer approximation as a final independent method;
no substitute control policy on solver failure.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import time
import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, minimize, linprog
from bess_model import BessModel


@dataclass(frozen=True)
class MPCWeights:
    q_excess: float
    r_effort: float

    def __post_init__(self):
        if not all(math.isfinite(v) and v >= 0 for v in (self.q_excess, self.r_effort)):
            raise ValueError('Weights must be finite and nonnegative; peak weight is fixed at 1')


@dataclass(frozen=True)
class MPCResult:
    power_kw: np.ndarray
    internal_kw: np.ndarray
    soc_pu: np.ndarray  # H+1, includes measured initial SOC
    pcc_kw: np.ndarray
    peak_kw: float  # includes historical peak
    objective: float
    peak_term: float
    excess_term: float
    effort_term: float
    loss_kwh: float
    throughput_kwh: float
    runtime_s: float
    iterations: int
    solver_message: str
    max_constraint_violation: float  # normalized constraints
    max_power_roundoff_kw: float
    effective_soc_min: float
    effective_soc_max: float
    solver_recovery: str = "none"
    recovery_gap: float | None = None
    lp_rounds: int = 0
    solver_path: str = "slsqp"
    initial_solver_status: int | None = None

    @property
    def p_ref_kw(self):
        return float(self.power_kw[0])


class MPCError(RuntimeError):
    pass


def horizon_until_midnight(issue, max_horizon, timezone='America/Los_Angeles'):
    """Number of 15-min starts remaining in local day, capped at max_horizon."""
    if isinstance(max_horizon, bool) or not isinstance(max_horizon, (int, np.integer)) or not 1 <= max_horizon <= 96:
        raise ValueError('max_horizon must be an integer in [1,96]')
    t = pd.Timestamp(issue)
    if t.tzinfo is None or pd.isna(t):
        raise ValueError('Timezone-aware issue required')
    t = t.tz_convert('UTC')
    if t != t.floor('15min'):
        raise ValueError('Issue must lie on the 15-minute UTC grid')
    next_day = t.tz_convert(timezone).normalize() + pd.DateOffset(days=1)
    n = (next_day.tz_convert('UTC') - t) / pd.Timedelta(minutes=15)
    if n != int(n) or n <= 0:
        raise ValueError('Invalid day boundary')
    return min(int(n), int(max_horizon))


def _g(u, a):
    return u + a*u*u


def _phi(w, a):
    return 2*w / (1+np.sqrt(1+4*a*w))


def solve_mpc(net_forecast_kw, soc_pu, historical_peak_kw, weights: MPCWeights,
              *, model: BessModel | None = None, threshold_kw=80.0,
              ftol=1e-10, maxiter=500):
    """One solve; caller must truncate forecast to the current local day.

    All costs normalized; q_peak=1. SOC is NOT clipped. If measured SOC lies
    inside physical but outside operational limits, widen only that bound to
    the measured value. First action independently obeys BessModel bounds;
    the predicted later states may use this widened envelope until replanning.
    Zero dispatch is always feasible, including with no PV for recovery.
    This is an explicitly logged marginal-state convention, not a safety proof.
    """
    b = BessModel() if model is None else model
    if not isinstance(weights, MPCWeights):
        raise TypeError('Supply explicit MPCWeights')
    d = np.asarray(net_forecast_kw, dtype=float)
    if d.ndim != 1 or not 1 <= len(d) <= 96 or not np.isfinite(d).all():
        raise ValueError('Expected 1..96 finite net-load predictions')
    s0, hist, th = float(soc_pu), float(historical_peak_kw), float(threshold_kw)
    if not all(map(math.isfinite, (s0, hist, th, ftol))) or hist < 0 or th <= 0 or ftol <= 0:
        raise ValueError('Invalid SOC, peak, threshold or solver tolerance')
    if not b.soc_physical_min <= s0 <= b.soc_physical_max:
        raise ValueError('Measured SOC outside physical bounds')
    if not isinstance(maxiter, int) or isinstance(maxiter, bool) or maxiter < 1:
        raise ValueError('maxiter must be a positive integer')
    H = len(d)
    P, a, dt, E = b.power_max_kw, b.loss_coeff_kw_inv, b.dt_h, b.capacity_kwh
    smin, smax = min(b.soc_min,s0), max(b.soc_max,s0)
    # PV-only in the forecast, not a guarantee on realized PCC.
    umin = -np.minimum(P, np.maximum(0., -d))
    umax = np.full(H, P)
    lo0, hi0 = b.power_bounds(s0)
    umin[0] = max(umin[0], lo0)
    umax[0] = min(umax[0], hi0)
    low, high = _g(umin,a)/P, _g(umax,a)/P
    # x=[w/Pmax, z/threshold]. All constraints well scaled.
    lb = np.r_[low, hist/th]
    ub = np.r_[high, np.inf]
    A = np.column_stack((np.tril(np.ones((H,H))), np.zeros(H)))
    cmin = (s0-smax)*E/(dt*P)
    cmax = (s0-smin)*E/(dt*P)
    linear = LinearConstraint(A, np.full(H,cmin), np.full(H,cmax))
    eye = np.eye(H)
    ratio = P/th
    dn = d/th
    qe, r = weights.q_excess, weights.r_effort

    def parts(x):
        v = x[:-1]
        un = _phi(v*P,a)/P
        du = 1/np.sqrt(1+4*a*P*v)
        pn = dn-ratio*un
        exc = np.maximum(pn-1,0.)
        return un,du,pn,exc

    def obj(x):
        un,_,_,exc = parts(x)
        return float(x[-1]+qe*np.mean(exc**2)+r*np.mean(un**2))

    def grad(x):
        un,du,_,exc = parts(x)
        return np.r_[(-2*qe*ratio*exc+2*r*un)*du/H, 1.]

    def peak_constraint(x):
        return x[-1]-parts(x)[2]

    def peak_jac(x):
        du = parts(x)[1]
        return np.column_stack((eye*(ratio*du),np.ones(H)))

    x0 = np.r_[np.zeros(H), max(hist, 0., float(np.max(d)))/th]
    tol = 1e-7  # unchanged feasibility tolerance
    gap_tol = 1e-6  # dimensionless objective; recovery only

    def constraint_violation(x):
        if not np.isfinite(x).all():
            return np.inf
        cs = np.cumsum(x[:-1])
        return max(0.,float(np.max(lb-x)),float(np.max(x-ub)),
                   float(np.max(cmin-cs)),float(np.max(cs-cmax)),
                   float(np.max(-peak_constraint(x))))

    def recovery_certificate(x):
        """Numerical primal/dual gap using convex tangent outer relaxation.

        For any feasible y, the objective tangent at x is a lower bound;
        the tangent of each concave peak constraint is an outer halfspace.
        Minimize the tangent on this polytope. Use LP dual multipliers and
        explicitly minimize remaining stationarity residual over finite bounds
        to obtain a numerical lower bound, not just the LP primal objective.
        """
        if constraint_violation(x) > tol:
            return None
        g = grad(x)
        J = peak_jac(x)
        M = np.vstack((A,-A,-J))
        rhs = np.r_[np.full(H,cmax),np.full(H,-cmin),peak_constraint(x)-J@x]
        # No optimum needs z above max(hist, max(d)+P, 0): reduce z alone.
        finite_ub = ub.copy()
        finite_ub[-1] = max(hist,0.,float(np.max(d))+P)/th
        if np.any(x > finite_ub+tol):
            return None
        lp = linprog(g,A_ub=M,b_ub=rhs,bounds=list(zip(lb,finite_ub)),method='highs')
        if not lp.success:
            return None
        dual = np.minimum(np.asarray(lp.ineqlin.marginals),0.)
        residual = g-M.T@dual
        lower_tangent = float(rhs@dual + np.minimum(residual*lb,residual*finite_ub).sum())
        gap = float(g@x-lower_tangent)
        if not math.isfinite(gap) or gap < -tol or gap > gap_tol:
            return None
        return max(0.,gap)

    def alternative_peak(x):
        # Exact equivalent: w >= g(max(d-z,-P)). When d-z<-P, the
        # inequality is redundant under the existing AC power lower bound.
        q = np.maximum(d-th*x[-1],-P)
        return x[:-1]-_g(q,a)/P

    def alternative_jac(x):
        q = d-th*x[-1]
        dz = np.where(q>-P,(th/P)*(1+2*a*q),0.)
        return np.column_stack((eye,dz))

    def cutting_plane_recovery(initial):
        """Separable convex LP outer approximation, with numerical dual bound.

        Decision variables [v (H), z, t (H)], t_j epigraph of interval cost.
        The LP energy and power constraints are exact. Tangents to convex
        costs and PCC powers are global lower bounds. Recover a feasible
        original point by lifting z to the true peak at each LP solution.
        """
        from scipy.sparse import csr_matrix, hstack, vstack, eye as speye, diags
        I = speye(H,format='csr')
        zero = csr_matrix((H,H))
        ones = csr_matrix(np.ones((H,1)))
        zero1 = csr_matrix((H,1))
        Ac = csr_matrix(A[:,:H])
        rows = [hstack((Ac,zero1,zero),format='csr'),
                hstack((-Ac,zero1,zero),format='csr')]
        bounds_rhs = [np.full(H,cmax),np.full(H,-cmin)]
        zmax = max(hist,0.,float(np.max(d))+P)/th
        def interval_cost(v):
            un,du,pn,exc = parts(np.r_[v,0.])
            return (qe*exc**2+r*un**2)/H, (-2*qe*ratio*exc+2*r*un)*du/H, pn, -ratio*du
        tmax = np.maximum(interval_cost(low)[0],interval_cost(high)[0])+1e-10
        l = np.r_[low,hist/th,np.zeros(H)]
        u = np.r_[high,zmax,tmax]
        c = np.r_[np.zeros(H),1.,np.ones(H)]
        best = x0.copy()
        def lift(v):
            v = np.clip(v,low,high)
            x = np.r_[v,0.]
            x[-1] = max(hist/th,0.,float(np.max(parts(x)[2])))
            return x
        def add(v):
            f,df,p,dp = interval_cost(v)
            rows.append(hstack((diags(df),zero1,-I),format='csr'))
            bounds_rhs.append(df*v-f)
            rows.append(hstack((diags(dp),-ones,zero),format='csr'))
            bounds_rhs.append(dp*v-p)
        # Endpoints and zero are valid tangent sites irrespective of SOC.
        for v in (low,high,np.zeros(H)):
            add(v)
        for x in initial:
            if np.isfinite(x).all():
                y=lift(x[:-1])
                add(y[:-1])
                if constraint_violation(y)<=tol and obj(y)<obj(best): best=y
        lower_bound = -np.inf
        for k in range(1,61):
            M=vstack(rows,format='csr'); rhs=np.concatenate(bounds_rhs)
            lp=linprog(c,A_ub=M,b_ub=rhs,bounds=list(zip(l,u)),method='highs',
                       options={'primal_feasibility_tolerance':1e-9,
                                'dual_feasibility_tolerance':1e-9})
            if not lp.success or not np.isfinite(lp.x).all():
                return None,None,k
            # Lagrangian lower bound from the LP multipliers, not its primal cost.
            dual=np.minimum(np.asarray(lp.ineqlin.marginals),0.)
            residual=c-M.T@dual
            bound=float(rhs@dual+np.minimum(residual*l,residual*u).sum())
            if not math.isfinite(bound): return None,None,k
            lower_bound=max(lower_bound,bound)
            y=lift(lp.x[:H])
            if constraint_violation(y)<=tol and obj(y)<obj(best): best=y
            gap=obj(best)-lower_bound
            if -tol<=gap<=gap_tol:
                from scipy.optimize import OptimizeResult
                return OptimizeResult(x=best,fun=obj(best),success=True,status=0,nit=k,
                                      message='convex LP outer approximation'),max(0.,gap),k
            add(y[:-1])
        return None,None,60

    def attempt(fun,jac,tolerance):
        return minimize(obj,x0,jac=grad,method='SLSQP',bounds=Bounds(lb,ub),
                        constraints=[linear,{'type':'ineq','fun':fun,'jac':jac}],
                        options={'ftol':tolerance,'maxiter':maxiter})

    from scipy.optimize import OptimizeResult
    t0 = time.perf_counter()
    recovery, gap, rounds = 'none', None, 0
    solver_path, initial_status = 'slsqp', None
    # Exact optimum: historical peak lower bound attained and both other
    # weighted terms vanish. Also exact if zero is the only feasible dispatch
    # (no charge allowed and no stored energy above the effective lower bound).
    zero_optimal = (float(np.max(d)) <= hist and (qe == 0 or float(np.max(d)) <= th))
    zero_only = cmax == 0. and np.all(low >= 0.)
    if zero_optimal or zero_only:
        solver_path = 'analytic_zero'
        message = 'Analytic optimum: zero dispatch attains objective lower bound' if zero_optimal else 'Analytic optimum: zero is only feasible dispatch'
        opt = OptimizeResult(x=x0.copy(),fun=obj(x0),success=True,status=0,nit=0,message=message)
        iterations = 0
    else:
        opt = attempt(peak_constraint,peak_jac,ftol)
        initial_status = int(opt.status)
        iterations = int(opt.nit)
        message = str(opt.message)
        # Every unsuccessful SLSQP termination (including status 4 and 9)
        # is eligible: the original problem has a known feasible point x0.
        # Invalid API inputs still raise before optimization; exceptions are
        # not swallowed. A failed solver never supplies an uncertified action.
        if not opt.success or constraint_violation(opt.x) > tol:
            gap = recovery_certificate(opt.x)
            if gap is not None:
                recovery = 'status8_certified' if initial_status == 8 else 'other_status_certified'
            else:
                retry = attempt(alternative_peak,alternative_jac,max(ftol,1e-8))
                iterations += int(retry.nit)
                message += '; equivalent peak retry: '+str(retry.message)
                gap = recovery_certificate(retry.x)
                if gap is not None:
                    opt = retry
                    recovery = 'equivalent_peak_certified'
                else:
                    recovered,gap,rounds=cutting_plane_recovery([opt.x,retry.x])
                    message += f'; convex LP recovery: {rounds} rounds'
                    if recovered is None:
                        raise MPCError(f'SLSQP and LP recovery failed (no feasible near-optimal certificate): {message}')
                    opt=recovered
                    recovery='lp_outer_certified'
            solver_path = recovery
    runtime = time.perf_counter()-t0
    x = opt.x
    violation = constraint_violation(x)
    if violation > tol:
        raise MPCError(f'Normalized constraint violation {violation:.3g}')
    # Only numerical roundoff at AC bounds is corrected, recorded explicitly.
    raw = _phi(x[:-1]*P,a)
    u = np.clip(raw,umin,umax)
    adjustment = float(np.max(np.abs(u-raw)))
    if adjustment > P*tol:
        raise MPCError('Power correction exceeds numerical tolerance')
    w = _g(u,a)
    soc = np.r_[s0,s0-dt/E*np.cumsum(w)]
    pcc = d-u
    peak = max(hist,0.,float(np.max(pcc)))
    if abs(peak/th-x[-1]) > tol:
        raise MPCError('Peak epigraph inconsistent with realized nominal optimum')
    if np.min(soc) < smin-tol or np.max(soc) > smax+tol:
        raise MPCError('SOC reconstruction violates effective bounds')
    if abs(b.limit_reference(float(u[0]),s0)-u[0]) > P*tol:
        raise MPCError('First reference violates BessModel bounds')
    pterm = peak/th
    eterm = float(qe*np.mean((np.maximum(pcc-th,0.)/th)**2))
    rterm = float(r*np.mean((u/P)**2))
    cost = pterm+eterm+rterm
    if cost > obj(x0)+tol or abs(cost-opt.fun)>tol:
        raise MPCError('Objective reconstruction or zero-dispatch comparison failed')
    for arr in (u,w,soc,pcc): arr.setflags(write=False)
    return MPCResult(u,w,soc,pcc,peak,cost,pterm,eterm,rterm,
                     float(dt*a*np.sum(u*u)),float(dt*np.sum(np.abs(u))),
                     runtime,iterations,message,violation,adjustment,smin,smax,recovery,gap,rounds,solver_path,initial_status)
