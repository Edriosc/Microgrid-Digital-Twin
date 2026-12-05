"""DT-01: deterministic energy twin core (no predictor or supervisor).

AC kW, kWh, SOC pu; one interval is BessModel.dt_h energy-hours.
Positive BESS power is discharge; positive PCC is import. Signed AC PV
allows replay of measured standby consumption; virtual forecasts are nonnegative.
A step never mutates the state or reads future profiles. No SOC clipping.
"""
from dataclasses import dataclass
import math
from bess_model import BessModel
from control_contract import ControlObservation

POWER_TOL_KW = 1e-5  # Existing controller contract, numerical roundoff only.


@dataclass(frozen=True)
class TwinState:
    soc_pu: float
    peak_kw: float


@dataclass(frozen=True)
class TwinStep:
    before: TwinState
    after: TwinState
    dt_h: float
    threshold_kw: float
    load_kw: float
    pv_kw: float
    requested_kw: float
    bess_kw: float
    pcc_kw: float
    loss_kw: float
    stored_delta_kwh: float

    @property
    def net_kw(self):
        return self.load_kw - self.pv_kw

    @property
    def reference_correction_kw(self):
        return abs(self.bess_kw - self.requested_kw)

    @property
    def grid_charge_kw(self):
        return max(0., max(-self.bess_kw, 0.) - max(-self.net_kw, 0.))

    def observation(self, time_s, timestamp_utc):
        """Virtual completed boundary: constant interval powers, no transients."""
        from datetime import timedelta
        if (not math.isfinite(time_s) or time_s <= 0 or
                timestamp_utc.utcoffset() != timedelta(0)):
            raise ValueError('Expected positive simulation time and UTC boundary')
        return ControlObservation(time_s, timestamp_utc, self.after.soc_pu,
            self.load_kw, self.pv_kw, self.pcc_kw, self.bess_kw,
            self.pcc_kw, self.load_kw, self.pv_kw, self.bess_kw, self.after.peak_kw)


@dataclass(frozen=True)
class EnergyTwin:
    model: BessModel = BessModel()
    threshold_kw: float = 80.0

    def __post_init__(self):
        if not math.isfinite(self.threshold_kw) or self.threshold_kw < 0:
            raise ValueError('Invalid threshold')

    def validate_state(self, state):
        if not isinstance(state, TwinState):
            raise TypeError('Expected TwinState')
        # Reuse the calibrated physical bounds, including recovery margins.
        self.model.power_bounds(state.soc_pu)
        if not math.isfinite(state.peak_kw) or state.peak_kw < 0:
            raise ValueError('Invalid import peak')
        return state

    def synchronize(self, observation):
        """New immutable snapshot of the measured boundary; no state estimation."""
        if not isinstance(observation, ControlObservation):
            raise TypeError('Expected completed ControlObservation')
        return self.validate_state(TwinState(observation.soc_pu, observation.peak_kw))

    def step(self, state, requested_kw, load_kw, pv_kw):
        """Advance one interval with an already selected command.

        Reject infeasible commands rather than silently replacing a policy.
        Only numerical corrections <= POWER_TOL_KW are permitted and logged.
        """
        self.validate_state(state)
        p, load, pv = map(float, (requested_kw, load_kw, pv_kw))
        if not all(map(math.isfinite, (p, load, pv))) or load < 0:
            raise ValueError('Invalid interval input')
        applied = self.model.limit_reference(p, state.soc_pu)
        if abs(applied-p) > POWER_TOL_KW:
            raise ValueError('Command outside BESS feasible power bounds')
        soc = self.model.predict_soc(state.soc_pu, applied)
        # A measured state in the physical margin is allowed, but cannot move
        # further outwards. Do not force it into the nominal operating range.
        lo = min(state.soc_pu, self.model.soc_min)
        hi = max(state.soc_pu, self.model.soc_max)
        if not lo-1e-12 <= soc <= hi+1e-12:
            raise RuntimeError('Predicted SOC outside admissible range')
        pcc = load-pv-applied
        after = self.validate_state(TwinState(soc, max(state.peak_kw, pcc, 0.)))
        loss = self.model.loss_kw(applied)
        return TwinStep(state, after, self.model.dt_h, self.threshold_kw,
                        load, pv, p, applied, pcc, loss,
                        self.model.capacity_kwh*(soc-state.soc_pu))

    def metrics(self, steps):
        """Aggregate a nonempty contiguous rollout, relative to its own start."""
        rows = tuple(steps)
        if not rows:
            raise ValueError('Empty rollout')
        for i, row in enumerate(rows):
            if (not isinstance(row, TwinStep) or row.dt_h != self.model.dt_h or
                    row.threshold_kw != self.threshold_kw or
                    (i and rows[i-1].after != row.before)):
                raise ValueError('Incompatible or discontinuous rollout')
        dt = self.model.dt_h
        total = lambda fn: dt*math.fsum(fn(r) for r in rows)
        initial, final = rows[0].before, rows[-1].after
        terminal = self.model.capacity_kwh*(final.soc_pu-initial.soc_pu)
        loss = total(lambda r: r.loss_kw)
        residual = terminal + total(lambda r: r.bess_kw) + loss
        if abs(residual) > 1e-7:
            raise RuntimeError('BESS energy balance failed')
        return dict(intervals=len(rows), duration_h=len(rows)*dt,
            peak_kw=final.peak_kw,
            future_peak_kw=max(0., max(r.pcc_kw for r in rows)),
            baseline_future_peak_kw=max(0., max(r.net_kw for r in rows)),
            import_kwh=total(lambda r: max(r.pcc_kw, 0.)),
            export_kwh=total(lambda r: max(-r.pcc_kw, 0.)),
            exceedance_kwh=total(lambda r: max(r.pcc_kw-self.threshold_kw, 0.)),
            throughput_kwh=total(lambda r: abs(r.bess_kw)),
            grid_charge_kwh=total(lambda r: r.grid_charge_kw),
            loss_kwh=loss, soc_initial_pu=initial.soc_pu,
            soc_final_pu=final.soc_pu,
            soc_min_pu=min(initial.soc_pu, *(r.after.soc_pu for r in rows)),
            soc_max_pu=max(initial.soc_pu, *(r.after.soc_pu for r in rows)),
            terminal_delta_kwh=terminal, terminal_deficit_kwh=max(0., -terminal),
            terminal_surplus_kwh=max(0., terminal), balance_residual_kwh=residual)
