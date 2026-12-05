"""Nominal energy model calibrated in BESS-01 and validated in BESS-03.

AC power in kW: positive discharge, negative charge. Energy in kWh, SOC in
pu, dt in energy-hours (not PLECS seconds). Constant power per interval.
No idle loss or transient model. This is not an electrical safety protection.
"""
from dataclasses import dataclass
import math

LOSS_COEFF_KW_INV = 0.0006098708061170931


@dataclass(frozen=True)
class BessModel:
    capacity_kwh: float = 100.0
    power_max_kw: float = 50.0
    loss_coeff_kw_inv: float = LOSS_COEFF_KW_INV
    soc_physical_min: float = 0.20
    soc_physical_max: float = 0.90
    soc_min: float = 0.201
    soc_max: float = 0.899
    dt_h: float = 0.25

    def __post_init__(self):
        vals = (self.capacity_kwh, self.power_max_kw, self.loss_coeff_kw_inv,
                self.soc_physical_min, self.soc_physical_max, self.soc_min,
                self.soc_max, self.dt_h)
        if not all(map(math.isfinite, vals)):
            raise ValueError('Nonfinite BESS parameters')
        if self.capacity_kwh <= 0 or self.power_max_kw <= 0 or self.dt_h <= 0:
            raise ValueError('Capacity, power and dt must be positive')
        if not 0 <= self.soc_physical_min <= self.soc_min < self.soc_max <= self.soc_physical_max <= 1:
            raise ValueError('Invalid SOC bounds')
        # Strict monotonicity of p+a*p^2 over the permitted power range.
        if not 0 <= 2*self.loss_coeff_kw_inv*self.power_max_kw < 1:
            raise ValueError('Loss coefficient outside monotonic model range')

    def _dt(self, dt_h):
        dt = self.dt_h if dt_h is None else float(dt_h)
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError('Invalid duration')
        return dt

    def _power(self, p_kw):
        p = float(p_kw)
        # Tiny measurement/rounding errors at the nominal rating are allowed;
        # larger extrapolations beyond the characterized range are rejected.
        if not math.isfinite(p) or abs(p) > self.power_max_kw+1e-5:
            raise ValueError('Power outside model range')
        return p

    def _soc(self, soc):
        s = float(soc)
        if not math.isfinite(s) or not 0 <= s <= 1:
            raise ValueError('Invalid SOC')
        return s

    def loss_kw(self, p_kw):
        p = self._power(p_kw)
        return self.loss_coeff_kw_inv*p*p

    def delta_energy_kwh(self, p_kw, dt_h=None):
        p = self._power(p_kw)
        return -self._dt(dt_h)*(p+self.loss_kw(p))

    def predict_soc(self, soc, p_kw, dt_h=None):
        """Unclipped prediction. Violations remain visible to the caller."""
        return self._soc(soc)+self.delta_energy_kwh(p_kw, dt_h)/self.capacity_kwh

    def power_bounds(self, soc, dt_h=None):
        """Return signed (minimum charge, maximum discharge) in kW.

        From a state inside the operational interval, these bounds guarantee
        nominal one-step feasibility. From a state outside that interval but
        within physical bounds, prohibit further movement outwards; returning
        to the interval may require a separate recovery policy. No SOC clipping.
        """
        s = self._soc(soc)
        if not self.soc_physical_min <= s <= self.soc_physical_max:
            raise ValueError('SOC outside physical limits')
        dt = self._dt(dt_h)
        a, pmax = self.loss_coeff_kw_inv, self.power_max_kw
        rd = max(0.0, (s-self.soc_min)*self.capacity_kwh/dt)
        rc = max(0.0, (self.soc_max-s)*self.capacity_kwh/dt)
        # Solve p+a*p^2 <= rd and c-a*c^2 <= rc, c=-p>=0.
        # Rationalized roots avoid cancellation at small a or SOC headroom.
        pd = pmax if rd >= pmax+a*pmax*pmax else 2*rd/(1+math.sqrt(1+4*a*rd))
        pc = pmax if rc >= pmax-a*pmax*pmax else 2*rc/(1+math.sqrt(1-4*a*rc))
        return -pc, pd

    def limit_reference(self, requested_kw, soc, dt_h=None):
        p = float(requested_kw)
        if not math.isfinite(p):
            raise ValueError('Nonfinite reference')
        lo, hi = self.power_bounds(soc, dt_h)
        return min(hi, max(lo, p))
