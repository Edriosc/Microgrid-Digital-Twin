
import xmlrpc.client
import numpy as np
import pandas as pd
from time import perf_counter


# ==========================================
# Configuracion
# ==========================================

proxy = xmlrpc.client.ServerProxy(
    "http://localhost:1080"
)

MODEL = "Micro-grid"

ABS_TOL = 1e-4
REL_TOL = 1e-5
MAX_STEP = 0.02
TIMEOUT = 120.0

TS = 15.0

COLUMNS = [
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
    "SOC_pu"
]

# Criterios preliminares de equivalencia.
# No corresponden a tolerancias del solver.

TOLERANCES = np.array(
    [1e-3] * 6 +      # Energias: 1 Wh
    [1e-2] * 5 +      # Potencias: 10 W
    [1e-6] +          # Residuo energetico
    [1e-5]            # SOC
)


# ==========================================
# Funcion de simulacion
# ==========================================

def simulate(duration, p_ref_kw, state=None):

    start = (
        0.0 if state is None
        else float(state["StopTime"])
    )

    stop = start + duration

    output_times = np.linspace(
        start,
        stop,
        int(round(duration / TS)) + 1
    ).tolist()

    solver_opts = {
        "Solver": "radau",
        "TimeSpan": float(duration),
        "Timeout": TIMEOUT,
        "AbsTol": ABS_TOL,
        "RelTol": REL_TOL,
        "MaxStep": MAX_STEP,
        "OutputTimes": output_times,
        "OutputTimesOption": "specified"
    }

    if state is None:

        solver_opts["StartTime"] = start

    else:

        solver_opts["InitialSystemState"] = state

    opts = {
        "OutputFormat": "Plain",

        "ModelVars": {
            "P_BESS_ref_W": float(
                p_ref_kw * 1000
            ),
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

    result = proxy.plecs.simulate(
        MODEL, opts
    )

    elapsed = perf_counter() - tic

    final_state = proxy.plecs.get(
        MODEL, "SystemState"
    )

    t = np.asarray(
        result["Time"], dtype=float
    )

    y = np.asarray(
        result["Values"], dtype=float
    ).T

    # Verificaciones

    assert y.shape == (len(output_times), 13)

    assert np.all(np.isfinite(t))
    assert np.all(np.isfinite(y))

    assert np.allclose(
        t, output_times,
        atol=1e-8, rtol=0
    )

    assert np.isclose(
        final_state["StopTime"],
        stop,
        atol=1e-8, rtol=0
    )

    print("Tiempo computacional [s]:", elapsed)
    print("SOC final:", y[-1, 12])
    print("P_BESS promedio [kW]:", y[-1, 8])

    return t, y, final_state, elapsed


# ==========================================
# Comparacion continua vs segmentada
# ==========================================

def compare(p_ref_kw):

    print("\n" + "=" * 65)

    print(
        f"PRUEBA DE EQUIVALENCIA: "
        f"P_ref = {p_ref_kw:+.1f} kW"
    )

    print("=" * 65)

    # --------------------------------------
    # Simulacion continua
    # --------------------------------------

    print("\nSIMULACION CONTINUA")

    t_a, y_a, state_a, runtime_a = simulate(
        duration=30,
        p_ref_kw=p_ref_kw
    )

    # --------------------------------------
    # Simulacion segmentada
    # --------------------------------------

    print("\nSIMULACION SEGMENTADA")

    t1, y1, state1, runtime1 = simulate(
        duration=15,
        p_ref_kw=p_ref_kw
    )

    t2, y2, state2, runtime2 = simulate(
        duration=15,
        p_ref_kw=p_ref_kw,
        state=state1
    )

    t_b = np.concatenate(
        (t1, t2[1:])
    )

    y_b = np.concatenate(
        (y1, y2[1:]),
        axis=0
    )

    runtime_b = runtime1 + runtime2

    # --------------------------------------
    # Equivalencia temporal
    # --------------------------------------

    assert t_a.shape == t_b.shape

    assert np.allclose(
        t_a, t_b,
        atol=1e-8, rtol=0
    )

    assert y_a.shape == y_b.shape

    # --------------------------------------
    # Comparacion numerica
    # --------------------------------------

    errors = np.abs(y_a - y_b)

    max_errors = np.max(
        errors, axis=0
    )

    boundary_errors = np.abs(
        y1[-1] - y2[0]
    )

    trajectory_ok = np.all(
        max_errors <= TOLERANCES
    )

    boundary_ok = np.all(
        boundary_errors <= TOLERANCES
    )

    df = pd.DataFrame({
        "Variable": COLUMNS,
        "Continua_final": y_a[-1],
        "Segmentada_final": y_b[-1],
        "Error_maximo": max_errors,
        "Error_frontera": boundary_errors,
        "Tolerancia": TOLERANCES,
        "Cumple": (
            (max_errors <= TOLERANCES)
            & (boundary_errors <= TOLERANCES)
        )
    })

    print("\nCOMPARACION NUMERICA")

    print(
        df.to_string(
            index=False,
            float_format=lambda x: f"{x:.6e}"
        )
    )

    # --------------------------------------
    # Comparacion computacional
    # --------------------------------------

    overhead = runtime_b / runtime_a

    print("\nDESEMPENO COMPUTACIONAL")

    print("Continua [s]:", runtime_a)
    print("Segmentada [s]:", runtime_b)
    print("Primer segmento [s]:", runtime1)
    print("Segundo segmento [s]:", runtime2)
    print("Factor de sobrecoste:", overhead)

    print(
        "Sobrecoste porcentual:",
        100 * (overhead - 1)
    )

    print("\nVERIFICACIONES")

    print("Equivalencia numerica:", trajectory_ok)
    print("Continuidad de frontera:", boundary_ok)

    approved = trajectory_ok and boundary_ok

    print(
        "RESULTADO:",
        "APROBADA" if approved else "REQUIERE REVISION"
    )

    return {
        "P_ref_kW": p_ref_kw,
        "Runtime_cont_s": runtime_a,
        "Runtime_seg_s": runtime_b,
        "Runtime_step1_s": runtime1,
        "Runtime_step2_s": runtime2,
        "Overhead": overhead,
        "Max_energy_error_kWh": np.max(
            max_errors[:6]
        ),
        "Max_power_error_kW": np.max(
            max_errors[6:11]
        ),
        "Max_SOC_error": max_errors[12],
        "Trajectory_ok": trajectory_ok,
        "Boundary_ok": boundary_ok,
        "Approved": approved
    }


# ==========================================
# Ejecucion de pruebas
# ==========================================

summary = []

for p_ref_kw in [0.0, 10.0]:

    result = compare(p_ref_kw)

    summary.append(result)

    print("\nRESUMEN PARCIAL")

    print(
        pd.DataFrame(summary).to_string(
            index=False,
            float_format=lambda x: f"{x:.6e}"
        ),
        flush=True
    )


# ==========================================
# Resumen final
# ==========================================

df_summary = pd.DataFrame(summary)

print("\n" + "=" * 65)
print("RESUMEN FINAL RPC-05")
print("=" * 65)

print(
    df_summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.6e}"
    )
)

approved = all(
    result["Approved"]
    for result in summary
)

if approved:

    print("\nRPC-05: EQUIVALENCIA APROBADA")

else:

    print("\nRPC-05: REQUIERE REVISION")

print("\nFIN DE LAS PRUEBAS")
