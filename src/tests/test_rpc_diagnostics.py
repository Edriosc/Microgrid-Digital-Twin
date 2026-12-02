
import xmlrpc.client
import numpy as np
from time import perf_counter

proxy = xmlrpc.client.ServerProxy(
    "http://localhost:1080"
)

MODEL = "Micro-grid"
TIMEOUT = 60.0


def simulate(p_ref_kw, duration, state=None):

    start = (
        0.0 if state is None
        else float(state["StopTime"])
    )

    stop = start + duration

    solver_opts = {
        "TimeSpan": float(duration),
        "Timeout": TIMEOUT,
        "OutputTimes": [start, stop],
        "OutputTimesOption": "specified"
    }

    if state is None:
        solver_opts["StartTime"] = start
    else:
        solver_opts["InitialSystemState"] = state

    opts = {
        "OutputFormat": "Plain",

        "ModelVars": {
            "P_BESS_ref_W": float(p_ref_kw * 1000),
            "Q_BESS_ref_var": 0.0
        },

        "SolverOpts": solver_opts
    }

    print(
        f"Simulando [{start}, {stop}] s | "
        f"P_ref = {p_ref_kw:+.1f} kW",
        flush=True
    )

    tic = perf_counter()

    result = proxy.plecs.simulate(MODEL, opts)

    elapsed = perf_counter() - tic

    final_state = proxy.plecs.get(
        MODEL, "SystemState"
    )

    t = np.asarray(result["Time"], dtype=float)
    y = np.asarray(result["Values"], dtype=float).T

    assert y.shape == (2, 13)
    assert np.all(np.isfinite(y))
    assert np.allclose(t, [start, stop])
    assert np.isclose(final_state["StopTime"], stop)

    print("Tiempo final:", final_state["StopTime"])
    print("SOC inicial:", y[0, 12])
    print("SOC final:", y[-1, 12])

    # Potencia neta BESS calculada directamente
    # mediante diferencias de energia.
    # Valida tambien para intervalos menores a 15 s.
    delta_e = (
        (y[-1, 3] - y[0, 3])
        - (y[-1, 4] - y[0, 4])
    )

    dt_h = duration * 60 / 3600

    print("P_BESS media [kW]:", delta_e / dt_h)
    print("Tiempo computacional:", elapsed)

    return final_state


def run_test(name, p_ref, duration, state=None):

    print("\n" + "=" * 50)
    print(name)
    print("=" * 50)

    try:
        final_state = simulate(
            p_ref, duration, state
        )

        print("ESTADO: COMPLETADA")
        return final_state

    except Exception as e:

        print("ESTADO: ERROR")
        print(type(e).__name__, str(e))
        return None


# ==========================================
# Generacion de estado inicial de referencia
# ==========================================

state15 = run_test(
    "BASELINE: 0 a 15 s, BESS en reposo",
    p_ref=0,
    duration=15
)

if state15 is None:
    raise SystemExit("Fallo del baseline")


# ==========================================
# Prueba A: restaurar sin cambiar referencia
# ==========================================

run_test(
    "A: Restauracion con P_ref = 0",
    p_ref=0,
    duration=15,
    state=state15
)


# ==========================================
# Prueba B: BESS activo sin restauracion
# ==========================================

run_test(
    "B: BESS activo desde t = 0",
    p_ref=10,
    duration=15
)


# ==========================================
# Prueba C: restaurar y cambiar referencia
# ==========================================

run_test(
    "C: Restauracion con P_ref = +10 kW",
    p_ref=10,
    duration=15,
    state=state15
)


# ==========================================
# Prueba D: restaurar y simular solo 1 s
# ==========================================

run_test(
    "D: Restauracion corta con P_ref = +10 kW",
    p_ref=10,
    duration=1,
    state=state15
)

print("\nFIN DEL DIAGNOSTICO")
