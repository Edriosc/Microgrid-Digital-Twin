"""DT-02: causal paired virtual rollouts, no supervisor or residual sampler.

The supplied trajectory is the virtual plant's future, not a controller input.
The live MPC adapter must be at the boundary BEFORE its next decide() call.
Both rollouts are hypothetical; neither modifies the live adapter or plant.
"""
from copy import copy
from dataclasses import dataclass
import math
import numpy as np
import pandas as pd

from digital_twin import EnergyTwin, TwinState, TwinStep
from control_contract import ControlDecision, ControlObservation
from forecasting import STEP, SIGNALS, utc_grid, issue_time
from mpc_control import MPCController, TS_SIM, THRESHOLD
from reactive_control import ReactiveConfig, decide

REACTIVE = ReactiveConfig(THRESHOLD, 'pv_only', None, None, energy_model='quadratic')


@dataclass(frozen=True)
class VirtualInterval:
    issue_utc: pd.Timestamp
    decision: ControlDecision
    transition: TwinStep
    mpc_audit: dict | None = None


@dataclass(frozen=True)
class Rollout:
    policy: str
    intervals: tuple[VirtualInterval, ...]
    metrics: dict

    @property
    def first_decision(self):
        return self.intervals[0].decision

    def frame(self):
        """Auditable interval records; no changes to original state."""
        rows = []
        for r in self.intervals:
            t = r.transition
            rows.append(dict(issue_utc=r.issue_utc, reason=r.decision.reason,
                p_ref_kw=t.requested_kw, bess_kw=t.bess_kw, load_kw=t.load_kw,
                pv_kw=t.pv_kw, pcc_kw=t.pcc_kw, loss_kw=t.loss_kw,
                soc_before=t.before.soc_pu, soc_after=t.after.soc_pu,
                peak_before_kw=t.before.peak_kw, peak_after_kw=t.after.peak_kw,
                reference_correction_kw=t.reference_correction_kw,
                **(r.mpc_audit or {})))
        return pd.DataFrame(rows)


@dataclass(frozen=True)
class PairedRollout:
    reactive: Rollout
    mpc: Rollout


def evaluate_policies(controller, observation, trajectory, *, initial_state=None):
    """Roll both policies forward on the same supplied virtual trajectory.

    controller: live MPCController before deciding at this boundary (2018 only).
    observation: last completed plant boundary, None only at episode start.
    trajectory: DataFrame with UTC-grid interval START index and load_kw,pv_kw.
        Nonnegative finite powers, contiguous, within the same local day. May
        end before midnight; metrics then cover only that supplied horizon.
    initial_state: TwinState required only for the initial zero-action boundary.

    The existing MPC decides with its nominal forecaster and past-only history.
    At subsequent virtual boundaries it sees completed virtual interval means,
    not the remaining trajectory. The original MPC adapter is never advanced.
    """
    if not isinstance(controller, MPCController):
        raise TypeError('Expected MPCController')
    twin = EnergyTwin(controller.bess, THRESHOLD)
    if twin.model != REACTIVE.quadratic_model():
        raise ValueError('Expected common calibrated BESS for both policies')
    if controller.k < 0 or not isinstance(controller.k, int):
        raise ValueError('Invalid controller interval counter')
    issue = controller.start + controller.k*STEP
    if issue >= controller.end:
        raise ValueError('Episode already complete')
    if controller.k == 0:
        if observation is not None or initial_state is None:
            raise ValueError('Initial boundary requires state and no observation')
        state = twin.validate_state(initial_state)
    else:
        if initial_state is not None or not isinstance(observation, ControlObservation):
            raise ValueError('Use measured observation at a completed boundary')
        if (issue_time(observation.timestamp_utc) != issue or
                observation.time_s != controller.k*TS_SIM):
            raise ValueError('Observation does not match current MPC boundary')
        if not all(map(math.isfinite, (observation.p_load_kw, observation.p_pv_kw,
                                       observation.p_load_avg_kw, observation.p_pv_avg_kw))):
            raise ValueError('Nonfinite observation powers')
        if observation.p_load_kw < 0 or observation.p_load_avg_kw < 0:
            raise ValueError('Negative load observation')
        state = twin.synchronize(observation)
    if not isinstance(trajectory, pd.DataFrame) or not len(trajectory):
        raise ValueError('Expected nonempty virtual trajectory')
    idx = utc_grid(trajectory.index)
    if not idx.equals(pd.date_range(issue, periods=len(idx), freq=STEP)):
        raise ValueError('Virtual trajectory must start at issue and be contiguous')
    if idx[-1]+STEP > controller.end:
        raise ValueError('Virtual trajectory crosses episode end')
    values = trajectory[list(SIGNALS)].to_numpy(dtype=float, copy=True)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError('Invalid virtual trajectory powers')
    values.setflags(write=False)
    # The real adapter's frozen forecaster is stateless. Copy its mutable
    # history and counter, not the underlying calibrated profile arrays.
    virtual_mpc = copy(controller)
    virtual_mpc.history = controller.history.copy(deep=True)

    def rollout(policy):
        s, obs = state, observation
        rows = []
        for j, t in enumerate(idx):
            if policy == 'mpc':
                action, audit = virtual_mpc.decide(obs)
            else:
                action, audit = decide(obs, REACTIVE), None
            # Read this interval's virtual exogenous powers only AFTER deciding.
            load, pv = values[j]
            transition = twin.step(s, action.p_ref_kw, load, pv)
            rows.append(VirtualInterval(t, action, transition, audit))
            s = transition.after
            obs = transition.observation((controller.k+j+1)*TS_SIM,
                                         (t+STEP).to_pydatetime())
        return Rollout(policy, tuple(rows), twin.metrics(r.transition for r in rows))

    return PairedRollout(reactive=rollout('reactive'), mpc=rollout('mpc'))
