"""Interfaz RPC de la microrred PLECS, con avance de un intervalo terciario.

Unidades externas: kW, kWh, pu; tiempo PLECS en segundos simulados.
El modelo debe estar abierto y tener los 20 canales RPC de RPC-06b.
"""
from dataclasses import dataclass
from time import perf_counter
import math
import xmlrpc.client

import numpy as np

CHANNELS = (
    "E_import_kWh",
    "E_export_kWh",
    "E_PV_kWh",
    "E_discharge_kWh",
    "E_charge_kWh",
    "E_load_kWh",
    "P_PCC_avg_kW",
    "P_PV_avg_kW",
    "P_BESS_avg_kW",
    "P_load_avg_kW",
    "P_peak_kW",
    "E_residual_kWh",
    "SOC_pu",
    "Va_bus_V",
    "Vb_bus_V",
    "Vc_bus_V",
    "I_BESS_d_A",
    "I_BESS_q_A",
    "P_BESS_W",
    "V_DC_BESS_V",
    "P_PCC_meas_W",
    "P_PV_meas_W",
    "P_load_meas_W",
)

TS_SIM = 15.0
ALPHA = 60.0
DT_H = TS_SIM * ALPHA / 3600.0
P_MAX_KW = 50.0
TIME_ATOL = 1e-8
BOUNDARY_ATOL = 1e-6
AVERAGE_ATOL = 1e-6


class NoRetryTransport(xmlrpc.client.Transport):
    """No repetir automaticamente una solicitud RPC tras un fallo de red."""
    def request(self, host, handler, request_body, verbose=False):
        return self.single_request(host, handler, request_body, verbose)


@dataclass(frozen=True)
class StepResult:
    start_s: float
    stop_s: float
    p_ref_kw: float
    initial: dict[str, float]
    final: dict[str, float]
    runtime_sim_s: float
    runtime_rpc_s: float
    boundary_error: float
    average_error_kw: float

    @property
    def stop_energy_h(self):
        return self.stop_s * ALPHA / 3600.0

    def as_record(self):
        return {
            "start_sim_s": self.start_s, "time_s": self.stop_s,
            "time_energy_h": self.stop_energy_h, "P_ref_kW": self.p_ref_kw,
            **self.final,
            "delta_SOC_pu": self.final["SOC_pu"] - self.initial["SOC_pu"],
            "runtime_sim_s": self.runtime_sim_s,
            "runtime_rpc_s": self.runtime_rpc_s,
            "boundary_error": self.boundary_error,
            "average_error_kW": self.average_error_kw,
        }


class PlecsInterface:
    """Una sesion de simulacion secuencial; no compartir entre procesos."""
    def __init__(self, url="http://localhost:1080", model="Micro-grid", timeout=120.0):
        self.model = model
        self.timeout = float(timeout)
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("timeout debe ser positivo y finito")
        self._proxy = xmlrpc.client.ServerProxy(url, transport=NoRetryTransport())
        self._closed = False
        self.reset()

    @property
    def time_s(self):
        return self._time_s

    @property
    def observation(self):
        """Ultima observacion realmente adquirida, o None antes del primer step."""
        if self._failed:
            raise RuntimeError("Sesion invalida: reiniciar antes de continuar")
        return None if self._last is None else dict(zip(CHANNELS, self._last.tolist()))

    def reset(self):
        """Descarta el estado guardado. El siguiente step parte de t=0.

        No ejecuta PLECS ni genera una medicion ficticia en t=0.
        No cancela una simulacion que ya este ejecutandose en PLECS.
        """
        if self._closed:
            raise RuntimeError("Interfaz cerrada")
        self._state = None
        self._last = None
        self._time_s = 0.0
        self._failed = False

    def step(self, p_ref_kw):
        """Aplica una consigna activa constante durante 15 s simulados.

        Q_ref permanece en cero. No se impone seguimiento exacto: las
        restricciones fisicas de la planta pueden limitar el despacho.
        """
        if self._closed or self._failed:
            raise RuntimeError("Interfaz cerrada o invalida; revisar antes de continuar")
        p_ref_kw = float(p_ref_kw)
        if not math.isfinite(p_ref_kw) or abs(p_ref_kw) > P_MAX_KW:
            raise ValueError("Referencia BESS fuera de [-50, 50] kW")

        start = self._time_s
        stop = start + TS_SIM
        solver_opts = {
            "Solver": "radau", "TimeSpan": TS_SIM, "Timeout": self.timeout,
            "AbsTol": 1e-4, "RelTol": 1e-5, "MaxStep": 0.02,
            "OutputTimes": [start, stop], "OutputTimesOption": "specified",
        }
        if self._state is None:
            solver_opts["StartTime"] = start
        else:
            solver_opts["InitialSystemState"] = self._state
        opts = {
            "OutputFormat": "Plain",
            "ModelVars": {"P_BESS_ref_W": p_ref_kw * 1000.0, "Q_BESS_ref_var": 0.0},
            "SolverOpts": solver_opts,
        }
        try:
            tic = perf_counter()
            result = self._proxy.plecs.simulate(self.model, opts)
            runtime_sim = perf_counter() - tic
            new_state = self._proxy.plecs.get(self.model, "SystemState")
            runtime_rpc = perf_counter() - tic

            t = np.asarray(result["Time"], dtype=float)
            y = np.asarray(result["Values"], dtype=float).T
            if t.shape != (2,) or y.shape != (2, len(CHANNELS)):
                raise RuntimeError(f"Contrato RPC incorrecto: Time={t.shape}, Values.T={y.shape}")
            if not np.all(np.isfinite(t)) or not np.all(np.isfinite(y)):
                raise RuntimeError("Datos RPC no finitos")
            if not np.allclose(t, [start, stop], atol=TIME_ATOL, rtol=0):
                raise RuntimeError(f"Tiempos RPC incorrectos: {t}")
            if not math.isclose(float(new_state["StopTime"]), stop, abs_tol=TIME_ATOL, rel_tol=0):
                raise RuntimeError("SystemState no corresponde al final del intervalo")

            # No exigir continuidad a variables algebraicas instantaneas
            # cuando se modifica la consigna.
            continuous = [0, 1, 2, 3, 4, 5, 12]
            boundary_error = 0.0 if self._last is None else float(np.max(
                np.abs(y[0, continuous] - self._last[continuous])
            ))
            if boundary_error > BOUNDARY_ATOL:
                raise RuntimeError(f"Discontinuidad de energia/SOC: {boundary_error}")
            delta_e = y[1, :6] - y[0, :6]
            expected = np.array([delta_e[0]-delta_e[1], delta_e[2],
                                 delta_e[3]-delta_e[4], delta_e[5]]) / DT_H
            average_error = float(np.max(np.abs(expected - y[1, 6:10])))
            if average_error > AVERAGE_ATOL:
                raise RuntimeError(f"Potencias promedio incoherentes: {average_error} kW")
            step_result = StepResult(
                start, stop, p_ref_kw,
                dict(zip(CHANNELS, y[0].tolist())),
                dict(zip(CHANNELS, y[1].tolist())),
                runtime_sim, runtime_rpc, boundary_error, average_error,
            )
        except BaseException:
            # Un timeout/cancelacion/fallo de red puede dejar PLECS ocupado.
            # Nunca continuar con un estado no confirmado.
            self._failed = True
            raise

        self._state = new_state
        self._last = y[1].copy()
        self._time_s = stop
        return step_result

    def close(self):
        """Cierra la conexion local; no cierra PLECS ni el modelo."""
        if not self._closed:
            self._proxy("close")()
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
