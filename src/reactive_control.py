"""First causal reactive peak-shaving policy. No real future data is accepted.

Energy limits are nominal planning estimates; the electrical plant retains
its own SOC/current/apparent-power protections. Efficiencies are explicit
parameters, not calibrated PLECS values. No terminal SOC target yet.
"""
from dataclasses import dataclass
import math
from control_contract import ControlObservation, ControlDecision


@dataclass(frozen=True)
class ReactiveConfig:
    threshold_kw: float
    charge_mode: str
    eta_charge: float
    eta_discharge: float
    capacity_kwh: float = 100.0
    power_kw: float = 50.0
    soc_min: float = 0.20
    soc_max: float = 0.90
    dt_h: float = 0.25

    def __post_init__(self):
        nums = (self.threshold_kw, self.eta_charge, self.eta_discharge,
                self.capacity_kwh, self.power_kw, self.soc_min, self.soc_max, self.dt_h)
        if not all(map(math.isfinite, nums)):
            raise ValueError('Nonfinite reactive configuration')
        if self.threshold_kw < 0 or self.capacity_kwh <= 0 or self.power_kw <= 0 or self.dt_h <= 0:
            raise ValueError('Invalid threshold, capacity, power or step')
        if not (0 < self.eta_charge <= 1 and 0 < self.eta_discharge <= 1):
            raise ValueError('Efficiencies must lie in (0,1]')
        if not 0 <= self.soc_min < self.soc_max <= 1:
            raise ValueError('Invalid SOC bounds')
        if self.charge_mode not in ('pv_only', 'grid_headroom'):
            raise ValueError('Unknown charge mode')


def decide(obs: ControlObservation | None, cfg: ReactiveConfig) -> ControlDecision:
    if obs is None:
        return ControlDecision(0.0, 'initial_zero_no_observation')
    net, soc = obs.net_kw, obs.soc_pu
    # Reconstruct net load rather than treating PCC under previous BESS action
    # as uncontrolled load. Positive command is discharge.
    discharge_limit = min(cfg.power_kw, max(0., (soc-cfg.soc_min)*cfg.capacity_kwh*cfg.eta_discharge/cfg.dt_h))
    charge_limit = min(cfg.power_kw, max(0., (cfg.soc_max-soc)*cfg.capacity_kwh/(cfg.eta_charge*cfg.dt_h)))
    if net > cfg.threshold_kw:
        p = min(net-cfg.threshold_kw, discharge_limit)
        return ControlDecision(p, 'peak_shaving' if p > 0 else 'discharge_blocked_soc')
    available = max(0., -net if cfg.charge_mode == 'pv_only' else cfg.threshold_kw-net)
    p = min(available, charge_limit)
    if p > 0:
        return ControlDecision(-p, 'charge_'+cfg.charge_mode)
    return ControlDecision(0., 'charge_blocked_soc' if available > 0 else 'idle')
