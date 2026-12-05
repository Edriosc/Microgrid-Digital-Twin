"""SUP-01: causal multiscenario supervisor; 2018 development only.

The operational API never accepts a future plant trajectory, a recorded first
reference, an oracle or an offline campaign. The live MPC is advanced once on
success; all virtual branches have independent history and SOC. Single-threaded.
"""
from copy import copy
from dataclasses import dataclass
import math
import time
import numpy as np
import pandas as pd

from control_contract import ControlDecision, ControlObservation
from digital_twin import EnergyTwin, TwinState
from forecast_uncertainty import ResidualLibrary
from forecasting import SIGNALS, STEP, issue_time, utc_grid
from mpc_control import MPCController, TS_SIM, THRESHOLD
from reactive_control import decide as reactive_decide
from twin_rollout import REACTIVE, VirtualInterval, Rollout
from twin_uncertainty import nominal_at_boundary
from twin_multiscenario import nested_scenarios

MAX_SCENARIOS = 8
ACTION_TOL_KW = 1e-9
PEAK_TOL_KW = 1e-7


def _clone(controller):
    # Forecaster and characterized BESS are shared read-only; history is not.
    c = copy(controller)
    c.history = controller.history.copy(deep=True)
    return c


def select_expected_peak(mpc_peaks, reactive_peaks):
    """Paired arithmetic means, never votes. Tie/no improvement -> MPC."""
    m = np.asarray(mpc_peaks, dtype=float)
    r = np.asarray(reactive_peaks, dtype=float)
    if (m.ndim != 1 or m.shape != r.shape or not len(m)
            or not np.isfinite(m).all() or not np.isfinite(r).all()
            or (m < 0).any() or (r < 0).any()):
        raise ValueError('Invalid paired peaks')
    qm = math.fsum(m) / len(m)
    qr = math.fsum(r) / len(r)
    # Same paired difference convention as DT-10 (roundoff only).
    delta = math.fsum(m-r) / len(m)
    return ('reactive' if delta > PEAK_TOL_KW else 'mpc'), qm, qr, delta


@dataclass(frozen=True)
class ScenarioEvaluation:
    index: int
    metadata: dict
    mpc: Rollout
    reactive: Rollout
    mpc_solves: int
    elapsed_s: float


@dataclass(frozen=True)
class SupervisorResult:
    decision: ControlDecision
    mpc_candidate: ControlDecision
    reactive_candidate: ControlDecision
    selected: str
    reason: str
    audit: dict
    mpc_audit: dict
    scenarios: tuple[ScenarioEvaluation, ...]

    def decision_record(self):
        """Flat scalar audit compatible with a future daily runner."""
        return {**self.audit, **self.mpc_audit}

    def scenario_records(self):
        """One row per branch/scenario; includes donor provenance and KPIs."""
        return [dict(boundary=self.audit['sup_boundary'],
                     scenario_index=s.index, branch=label,
                     first_reference_kw=r.first_decision.p_ref_kw,
                     pair_mpc_solves=s.mpc_solves, pair_elapsed_s=s.elapsed_s,
                     **s.metadata, **r.metrics)
                for s in self.scenarios
                for label, r in (('MM', s.mpc), ('RM', s.reactive))]


def _evaluate_pair(advanced, twin, state, nominal, virtual, index,
                   m_action, r_action, m_audit):
    """Deterministic continuation using the already advanced current MPC.

    This is an operational primitive: no re-solving the current candidate,
    no replay cache, no Bernoulli draw. Only the virtual plant uses powers.
    """
    t0 = time.perf_counter()
    frame = virtual.frame
    idx = utc_grid(frame.index)
    if not len(idx) or not idx.equals(nominal.index):
        raise ValueError('Virtual trajectory differs from nominal target grid')
    issue = advanced.start + (advanced.k-1)*STEP
    if idx[0] != issue or idx[-1]+STEP > advanced.end:
        raise ValueError('Invalid virtual episode boundary')
    powers = frame[list(SIGNALS)].to_numpy(float, copy=True)
    if not np.isfinite(powers).all() or (powers < 0).any():
        raise ValueError('Invalid virtual powers')
    powers.setflags(write=False)
    k = advanced.k-1

    def branch(label, action, audit):
        c = _clone(advanced)
        s = state
        rows = []
        for j, t in enumerate(idx):
            if j:
                action, audit = c.decide(obs)
            # No reading current/future virtual powers by the controller.
            transition = twin.step(s, action.p_ref_kw, *powers[j])
            rows.append(VirtualInterval(t, action, transition, audit))
            s = transition.after
            obs = transition.observation((k+j+1)*TS_SIM,
                                         (t+STEP).to_pydatetime())
        return Rollout(label, tuple(rows), twin.metrics(x.transition for x in rows))

    m = branch('mpc', m_action, dict(m_audit))
    r = branch('reactive', r_action, None)
    return ScenarioEvaluation(index, dict(virtual.metadata), m, r,
                              2*(len(idx)-1), time.perf_counter()-t0)


class Supervisor:
    """Own the decision schedule of an existing MPCController (one per day).

    Do not also call controller.decide() externally. On exceptions the live
    counter/history remain at the original boundary; errors propagate. The
    caller must stop/log the failed episode, not silently apply another action.
    """
    def __init__(self, controller, library):
        if not isinstance(controller, MPCController):
            raise TypeError('Expected MPCController')
        if not isinstance(library, ResidualLibrary):
            raise TypeError('Expected validated ResidualLibrary')
        self.controller = controller
        self.library = library
        self.twin = EnergyTwin(controller.bess, THRESHOLD)
        if self.twin.model != REACTIVE.quadratic_model():
            raise ValueError('Expected common characterized BESS')

    def decide(self, observation):
        """Return SupervisorResult; update the live MPC only on success."""
        t0 = time.perf_counter()
        c = self.controller
        k = c.k
        if not isinstance(k, int) or isinstance(k, bool) or k < 0:
            raise ValueError('Invalid controller counter')
        issue = c.start+k*STEP
        if issue >= c.end:
            raise ValueError('Episode already complete')
        state = None
        if k == 0:
            if observation is not None:
                raise ValueError('First boundary must have no observation')
        else:
            if not isinstance(observation, ControlObservation):
                raise ValueError('Expected completed observation')
            if (issue_time(observation.timestamp_utc) != issue
                    or observation.time_s != k*TS_SIM):
                raise ValueError('Observation does not match current boundary')
            fields = (observation.p_load_kw, observation.p_pv_kw,
                      observation.p_pcc_kw, observation.p_bess_kw,
                      observation.p_load_avg_kw, observation.p_pv_avg_kw,
                      observation.p_pcc_avg_kw, observation.p_bess_avg_kw)
            if (not np.isfinite(fields).all() or observation.p_load_kw < 0
                    or observation.p_load_avg_kw < 0):
                raise ValueError('Invalid observation powers')
            state = self.twin.synchronize(observation)
        # Transaction: compute the real candidate on a temporary adapter; the
        # original remains pre-decision for nominal_at_boundary. No duplicate
        # first solve and no duplicate completed measurement insertion.
        advanced = _clone(c)
        m, ma = advanced.decide(observation)
        r = reactive_decide(observation, REACTIVE)
        if not np.isfinite([m.p_ref_kw, r.p_ref_kw]).all():
            raise ValueError('Nonfinite candidate')
        if state is not None:
            for action in (m, r):
                if abs(self.twin.model.limit_reference(action.p_ref_kw,
                           state.soc_pu)-action.p_ref_kw) > 1e-5:
                    raise ValueError('Candidate outside BESS bounds')
        elif m.p_ref_kw != 0. or r.p_ref_kw != 0.:
            raise ValueError('Initial references must be zero')
        scenarios = []
        selected = 'mpc'
        qm = qr = delta = None
        eligible = None
        if k == 0:
            reason = 'initial_zero'
        elif abs(m.p_ref_kw-r.p_ref_kw) <= ACTION_TOL_KW:
            reason = 'equal_references'
        else:
            nominal = nominal_at_boundary(c, observation)
            if (ma['mpc_horizon'] != len(nominal)
                    or ma['mpc_fallback_points'] != int(nominal.used_profile_fallback.sum())):
                raise RuntimeError('MPC / twin nominal mismatch')
            for signal in ('load_kw', 'pv_kw', 'net_kw'):
                if not np.isclose(ma['mpc_forecast_'+signal], nominal[signal].iloc[0],
                                  rtol=0, atol=1e-9):
                    raise RuntimeError('MPC / twin nominal mismatch')
            # Explicit empty-chronological-prefix test, NOT broad exception
            # handling. Corrupt data/solver errors must propagate.
            eligible = int((self.library.eligible &
                            (self.library.issues+96*STEP <= c.start)).sum())
            if eligible == 0:
                reason = 'fallback_mpc_no_completed_donors'
            else:
                seen = set()
                pool_size = None
                pool_level = None
                for index, virtual in nested_scenarios(self.library, nominal,
                                                       c.start, MAX_SCENARIOS):
                    meta = virtual.metadata
                    donor = int(meta['donor_index'])
                    pool = int(meta['pool_size'])
                    if (index != len(scenarios)+1 or donor in seen
                            or not 0 <= donor < len(self.library.issues)
                            or not self.library.eligible[donor]
                            or self.library.issues[donor]+96*STEP > c.start
                            or pd.Timestamp(meta['donor_window_end_utc']) != self.library.issues[donor]+96*STEP
                            or pd.Timestamp(meta['donor_issue_utc']) != self.library.issues[donor]
                            or pd.Timestamp(meta['issue_utc']) != issue
                            or int(meta['horizon_intervals']) != len(nominal)
                            or not 1 <= pool <= eligible):
                        raise RuntimeError('Invalid chronological scenario metadata')
                    if pool_size is None:
                        pool_size, pool_level = pool, meta['pool_level']
                        if int(meta['seed']) != 42:
                            raise RuntimeError('First scenario must use seed 42')
                    elif pool != pool_size or meta['pool_level'] != pool_level:
                        raise RuntimeError('Donor pool changed')
                    seen.add(donor)
                    scenarios.append(_evaluate_pair(advanced, self.twin, state,
                                      nominal, virtual, index, m, r, ma))
                if not scenarios or len(scenarios) != min(MAX_SCENARIOS, pool_size):
                    raise RuntimeError('Incomplete scenario prefix')
                selected, qm, qr, delta = select_expected_peak(
                    [s.mpc.metrics['peak_kw'] for s in scenarios],
                    [s.reactive.metrics['peak_kw'] for s in scenarios])
                reason = ('expected_peak_reactive' if selected == 'reactive' else
                          'expected_peak_mpc' if delta < -PEAK_TOL_KW else
                          'expected_peak_tie_mpc')
        action = m if selected == 'mpc' else r
        decision = ControlDecision(action.p_ref_kw, 'supervisor_'+reason)
        audit = dict(sup_issue_utc=issue.isoformat(), sup_boundary=k,
                     sup_soc_pu=None if state is None else state.soc_pu,
                     sup_peak_hist_kw=None if state is None else state.peak_kw,
                     sup_mpc_ref_kw=m.p_ref_kw, sup_reactive_ref_kw=r.p_ref_kw,
                     sup_mpc_reason=m.reason, sup_reactive_reason=r.reason,
                     sup_selected=selected, sup_reason=reason,
                     sup_reference_kw=action.p_ref_kw,
                     sup_q_mpc_kw=qm, sup_q_reactive_kw=qr, sup_delta_kw=delta,
                     sup_requested_s=MAX_SCENARIOS, sup_effective_s=len(scenarios),
                     sup_eligible_donors=eligible,
                     sup_pool_size=scenarios[0].metadata['pool_size'] if scenarios else None,
                     sup_pool_level=scenarios[0].metadata['pool_level'] if scenarios else None,
                     sup_real_mpc_solves=int(k>0),
                     sup_virtual_mpc_solves=sum(s.mpc_solves for s in scenarios),
                     sup_elapsed_s=time.perf_counter()-t0)
        result = SupervisorResult(decision, m, r, selected, reason, audit,
                                  dict(ma), tuple(scenarios))
        if advanced.k != k+1:
            raise RuntimeError('MPC did not advance exactly once')
        c.history = advanced.history
        c.k = advanced.k
        return result
