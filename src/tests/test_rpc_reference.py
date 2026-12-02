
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
ALPHA = 60.0

REFERENCES = [0.0, 10.0, -10.0, 0.0]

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


# ==========================================
# Baseline anterior: AbsTol Auto
# ==========================================

BASELINE_RUNTIME = 1113.4490716999971

BASELINE_P_BESS = np.array([
    -0.00029854679663485813,
    9.9984014093646,
    -9.995032061981744,
    -0.0015992992494755498
])

BASELINE_P_PCC = np.array([
    39.117065942665604,
    29.065815791277373,
    48.90919446565266,
    39.66675425301831
])

BASELINE_SOC = np.array([
    0.5999987720437582,
    0.574852213260531,
    0.5996798305099391,
    0.5996859290659797
])


# ==========================================
# Funcion de simulacion
# ==========================================

def simulate_step(p_ref_kw, state=None):

    start = (
        0.0 if state is None
        else float(state["StopTime"])
    )

    stop = start + TS

    solver_opts = {
        "Solver": "radau",
        "TimeSpan": TS,
        "Timeout": TIMEOUT,
        "AbsTol": ABS_TOL,
        "RelTol": REL_TOL,
        "MaxStep": MAX_STEP,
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
            "P_BESS_ref_W": float(
                p_ref_kw * 1000
            ),
            "Q_BESS_ref_var": 0.0
        },

        "SolverOpts": solver_opts
    }

    tic = perf_counter()

    result = proxy.plecs.simulate(
        MODEL, opts
    )

    simulation_runtime = perf_counter() - tic

    new_state = proxy.plecs.get(
        MODEL, "SystemState"
    )

    total_runtime = perf_counter() - tic

    t = np.asarray(
        result["Time"], dtype=float
    )

    y = np.asarray(
        result["Values"], dtype=float
    ).T

    assert t.shape == (2,)
    assert y.shape == (2, 13)

    assert np.all(np.isfinite(y))

    assert np.allclose(
        t, [start, stop],
        atol=1e-8, rtol=0
    )

    assert np.isclose(
        new_state["StopTime"],
        stop,
        atol=1e-8, rtol=0
    )

    return (
        t,
        y,
        new_state,
        simulation_runtime,
        total_runtime
    )


# ==========================================
# Ejecucion de la secuencia
# ==========================================

state = None
previous_end = None
records = []

dt_h = TS * ALPHA / 3600

for k, p_ref in enumerate(REFERENCES):

    print("\n" + "=" * 60)

    print(
        f"SEGMENTO {k + 1} | "
        f"P_ref = {p_ref:+.1f} kW",
        flush=True
    )

    print("=" * 60)

    t, y, state, runtime, total = simulate_step(
        p_ref, state
    )

    # --------------------------------------
    # Continuidad de estados energeticos
    # --------------------------------------

    boundary_error = 0.0

    if previous_end is not None:

        indices = [0, 1, 2, 3, 4, 5, 12]

        boundary_error = np.max(
            np.abs(
                y[0, indices]
                - previous_end[indices]
            )
        )

        assert boundary_error <= 1e-6

    # --------------------------------------
    # Verificacion de potencias promedio
    # --------------------------------------

    delta_e = y[-1, :6] - y[0, :6]

    expected_power = np.array([
        (delta_e[0] - delta_e[1]) / dt_h,
        delta_e[2] / dt_h,
        (delta_e[3] - delta_e[4]) / dt_h,
        delta_e[5] / dt_h
    ])

    measured_power = y[-1, 6:10]

    avg_power_error = np.max(
        np.abs(
            expected_power - measured_power
        )
    )

    # --------------------------------------
    # Almacenamiento
    # --------------------------------------

    row = dict(zip(COLUMNS, y[-1]))

    row["time_s"] = t[-1]
    row["P_ref_kW"] = p_ref

    row["runtime_s"] = runtime
    row["total_runtime_s"] = total

    row["delta_SOC_pu"] = (
        y[-1, 12] - y[0, 12]
    )

    row["boundary_error"] = boundary_error
    row["avg_power_error_kW"] = avg_power_error

    records.append(row)

    previous_end = y[-1].copy()

    # --------------------------------------
    # Resultados del segmento
    # --------------------------------------

    print("Tiempo final:", t[-1])

    print(
        "P_BESS promedio [kW]:",
        row["P_BESS_avg_kW"]
    )

    print(
        "P_PCC promedio [kW]:",
        row["P_PCC_avg_kW"]
    )

    print("SOC:", row["SOC_pu"])

    print("Error frontera:", boundary_error)

    print(
        "Error potencias promedio:",
        avg_power_error
    )

    print("Tiempo simulacion:", runtime)
    print("Tiempo total RPC:", total)


# ==========================================
# Organizacion de resultados
# ==========================================

df = pd.DataFrame(records)

p_ref = np.asarray(REFERENCES)

p_bess = df["P_BESS_avg_kW"].to_numpy()
p_pcc = df["P_PCC_avg_kW"].to_numpy()

soc = df["SOC_pu"].to_numpy()

delta_soc = df["delta_SOC_pu"].to_numpy()

runtime = df["runtime_s"].sum()
total_runtime = df["total_runtime_s"].sum()


# ==========================================
# Comparacion con AbsTol Auto
# ==========================================

error_bess = np.abs(
    p_bess - BASELINE_P_BESS
)

error_pcc = np.abs(
    p_pcc - BASELINE_P_PCC
)

error_soc = np.abs(
    soc - BASELINE_SOC
)

df_comparison = pd.DataFrame({
    "time_s": df["time_s"],
    "P_ref_kW": p_ref,

    "P_BESS_Auto_kW": BASELINE_P_BESS,
    "P_BESS_new_kW": p_bess,
    "Error_BESS_kW": error_bess,

    "P_PCC_Auto_kW": BASELINE_P_PCC,
    "P_PCC_new_kW": p_pcc,
    "Error_PCC_kW": error_pcc,

    "SOC_Auto": BASELINE_SOC,
    "SOC_new": soc,
    "Error_SOC": error_soc
})

print("\nCOMPARACION CON ABSTOL AUTO")

print(
    df_comparison.to_string(
        index=False,
        float_format=lambda x: f"{x:.9e}"
    )
)


# ==========================================
# Verificaciones funcionales
# ==========================================

tracking_error = np.abs(
    p_bess - p_ref
)

tracking_ok = np.all(
    tracking_error <= 1.0
)

discharge_ok = (
    p_bess[1] > 0
    and delta_soc[1] < 0
)

charge_ok = (
    p_bess[2] < 0
    and delta_soc[2] > 0
)

soc_ok = df["SOC_pu"].between(
    0.2, 0.9
).all()

balance_ok = (
    df["E_residual_kWh"].abs().max()
    <= 1e-6
)

boundary_ok = (
    df["boundary_error"].max()
    <= 1e-6
)

average_power_ok = (
    df["avg_power_error_kW"].max()
    <= 1e-6
)

# Criterios preliminares de equivalencia
# respecto de la simulacion anterior.

baseline_power_ok = (
    np.max(error_bess) <= 1e-2
    and np.max(error_pcc) <= 1e-2
)

baseline_soc_ok = (
    np.max(error_soc) <= 1e-5
)


# ==========================================
# Resumen final
# ==========================================

print("\nRESUMEN DE OPERACION")

print(
    df[[
        "time_s",
        "P_ref_kW",
        "P_BESS_avg_kW",
        "P_PCC_avg_kW",
        "SOC_pu",
        "delta_SOC_pu",
        "runtime_s",
        "total_runtime_s"
    ]].to_string(index=False)
)

print("\nPRECISION NUMERICA")

print(
    "Error maximo BESS [kW]:",
    np.max(error_bess)
)

print(
    "Error maximo PCC [kW]:",
    np.max(error_pcc)
)

print(
    "Error maximo SOC [pu]:",
    np.max(error_soc)
)

print(
    "Error maximo seguimiento [kW]:",
    np.max(tracking_error)
)

print("\nDESEMPENO COMPUTACIONAL")

print("Tiempo anterior [s]:", BASELINE_RUNTIME)
print("Tiempo actual simulaciones [s]:", runtime)
print("Tiempo total RPC [s]:", total_runtime)

print(
    "Factor de aceleracion:",
    BASELINE_RUNTIME / runtime
)

print(
    "Reduccion de tiempo [%]:",
    100 * (1 - runtime / BASELINE_RUNTIME)
)

print(
    "Estimacion diaria RPC [min]:",
    total_runtime / len(REFERENCES) * 96 / 60
)

print("\nVERIFICACIONES")

checks = {
    "Seguimiento de referencias": tracking_ok,
    "Descarga correcta": discharge_ok,
    "Carga correcta": charge_ok,
    "SOC dentro de limites": soc_ok,
    "Balance energetico": balance_ok,
    "Continuidad de frontera": boundary_ok,
    "Potencias promedio coherentes": average_power_ok,
    "Equivalencia de potencia con Auto": baseline_power_ok,
    "Equivalencia de SOC con Auto": baseline_soc_ok
}

for name, passed in checks.items():
    print(f"{name}: {passed}")

approved = all(checks.values())

if approved:
    print("\nRPC-06a: APROBADA")
else:
    print("\nRPC-06a: REQUIERE REVISION")

