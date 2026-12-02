"""Causal controller input: a completed RPC boundary, never the real timeline."""
from dataclasses import dataclass
from datetime import datetime, timedelta
import math


@dataclass(frozen=True)
class ControlObservation:
    time_s: float
    timestamp_utc: datetime
    soc_pu: float
    p_load_kw: float
    p_pv_kw: float
    p_pcc_kw: float
    p_bess_kw: float
    p_pcc_avg_kw: float
    p_load_avg_kw: float
    p_pv_avg_kw: float
    p_bess_avg_kw: float
    peak_kw: float

    @property
    def net_kw(self):
        """Net load before BESS dispatch, at the measured AC boundary."""
        return self.p_load_kw - self.p_pv_kw

    @classmethod
    def from_sample(cls, time_s, sample, start_utc, alpha):
        time_s, alpha = float(time_s), float(alpha)
        if not math.isfinite(time_s) or time_s <= 0 or not math.isfinite(alpha) or alpha <= 0:
            raise ValueError('Expected a completed positive-time boundary')
        if start_utc.tzinfo is None or start_utc.utcoffset() != timedelta(0):
            raise ValueError('Start timestamp must be UTC')
        names = ('SOC_pu', 'P_load_meas_W', 'P_PV_meas_W', 'P_PCC_meas_W',
                 'P_BESS_W', 'P_PCC_avg_kW', 'P_load_avg_kW', 'P_PV_avg_kW',
                 'P_BESS_avg_kW', 'P_peak_kW')
        vals = [float(sample[key]) for key in names]
        if not all(map(math.isfinite, vals)):
            raise ValueError('Nonfinite controller observation')
        if not 0 <= vals[0] <= 1:
            raise ValueError('SOC outside [0,1]')
        vals[1:5] = [v / 1000 for v in vals[1:5]]
        return cls(time_s, start_utc + timedelta(seconds=time_s*alpha), *vals)


@dataclass(frozen=True)
class ControlDecision:
    p_ref_kw: float
    reason: str


def decision_record(obs, decision):
    """Audit the information actually available BEFORE the action."""
    return {
        'decision_reason': decision.reason,
        'decision_observation_time_s': None if obs is None else obs.time_s,
        'decision_observation_utc': None if obs is None else obs.timestamp_utc.isoformat(),
        'decision_soc_pu': None if obs is None else obs.soc_pu,
        'decision_load_kw': None if obs is None else obs.p_load_kw,
        'decision_pv_kw': None if obs is None else obs.p_pv_kw,
        'decision_pcc_kw': None if obs is None else obs.p_pcc_kw,
        'decision_bess_kw': None if obs is None else obs.p_bess_kw,
        'decision_net_kw': None if obs is None else obs.net_kw,
        'decision_peak_kw': None if obs is None else obs.peak_kw,
    }
