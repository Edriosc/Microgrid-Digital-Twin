
import xmlrpc.client
import numpy as np
import pandas as pd
from time import perf_counter


# ==========================================
# Configuracion general
# ==========================================

proxy = xmlrpc.client.ServerProxy(
    "http://localhost:1080"
)

MODEL = "Micro-grid"
TIMEOUT = 120.0

TOLERANCES = [1e-4, 1e-6]

# Resultados de la restauracion con AbsTol Auto
# obtenidos en la prueba anterior.

AUTO_RUNTIME = 49.5935453
AUTO_SAMPLES = 101330
AUTO_MEDIAN_STEP = 9.916344307470126e-6


# ==========================================
# Funcion de simulacion
# ==========================================

def simulate(
    duration,
    output_times,
    state=None,
    abs_tol=None
):

    solver_opts = {
        "TimeSpan": float(duration),
        "Timeout": TIMEOUT,
        "OutputTimes": output_times,
        "OutputTimesOption": "range",
        "Refine": 1
    }

    if state is None:
        solver_opts["StartTime"] = 0.0
    else:
        solver_opts["InitialSystemState"] = state

    if abs_tol is not None:
        solver_opts["AbsTol"] = float(abs_tol)

    opts = {
        "OutputFormat": "Plain",

        "ModelVars": {
            "P_BESS_ref_W": 0.0,
            "Q_BESS_ref_var": 0.0
        },

        "SolverOpts": solver_opts
    }

    tic = perf_counter()

    result = proxy.plecs.simulate(
        MODEL,
        opts
    )

    elapsed = perf_counter() - tic

    final_state = proxy.plecs.get(
        MODEL,
        "SystemState"
    )

    t = np.asarray(
        result["Time"],
        dtype=float
    )

    y = np.asarray(
        result["Values"],
        dtype=float
    ).T

    # Verificaciones de integridad

    assert t.size > 0
    assert y.shape == (len(t), 13)

    assert np.all(np.isfinite(t))
    assert np.all(np.isfinite(y))

    assert np.all(np.diff(t) >= 0)

    assert np.isclose(
        t[-1],
        output_times[-1],
        atol=1e-8,
        rtol=0
    )

    assert np.isclose(
        final_state["StopTime"],
        output_times[-1],
        atol=1e-8,
        rtol=0
    )

    return t, y, final_state, elapsed


# ==========================================
# Estadisticas del solver
# ==========================================

def statistics(name, t, elapsed):

    dt = np.diff(t)

    repeated = np.sum(dt == 0)

    dt = dt[dt > 0]

    print("\n" + name)
    print("-" * 60)

    print("Tiempo computacional:", elapsed)
    print("Muestras:", len(t))
    print("Tiempos repetidos:", repeated)
    print("Incrementos positivos:", len(dt))

    if dt.size == 0:
        raise RuntimeError(
            "No hay suficientes muestras"
        )

    print("Paso minimo [s]:", np.min(dt))
    print("Paso maximo [s]:", np.max(dt))
    print("Paso medio [s]:", np.mean(dt))
    print("Paso mediano [s]:", np.median(dt))

    print(
        "Percentil 5 [s]:",
        np.percentile(dt, 5)
    )

    print(
        "Percentil 95 [s]:",
        np.percentile(dt, 95)
    )

    return {
        "Samples": len(t),
        "Runtime_s": elapsed,
        "Min_step_us": np.min(dt) * 1e6,
        "Max_step_us": np.max(dt) * 1e6,
        "Mean_step_us": np.mean(dt) * 1e6,
        "Median_step_us": np.median(dt) * 1e6,
        "P5_step_us": np.percentile(dt, 5) * 1e6,
        "P95_step_us": np.percentile(dt, 95) * 1e6
    }


# ==========================================
# A: Simulacion continua de referencia
# ==========================================

print(
    "\nA: SIMULACION CONTINUA 0-16 s",
    flush=True
)

t_a, y_a, state_a, runtime_a = simulate(
    duration=16,
    output_times=[15.0, 16.0]
)

stats_a = statistics(
    "A: Pasos entre 15 y 16 s",
    t_a,
    runtime_a
)

# Guardar referencia numerica

soc_ref = y_a[-1, 12]
energy_ref = y_a[-1, :6].copy()

print("\nESTADO FINAL DE REFERENCIA")

print("SOC:", soc_ref)
print("Energias [kWh]:", energy_ref)


# ==========================================
# B: Generacion del estado inicial
# ==========================================

print(
    "\nB: GENERACION DE ESTADO EN t = 15 s",
    flush=True
)

_, _, state15, runtime15 = simulate(
    duration=15,
    output_times=[14.99, 15.0]
)

assert np.isclose(
    state15["StopTime"],
    15.0,
    atol=1e-8,
    rtol=0
)

print("Tiempo final:", state15["StopTime"])
print("Tiempo computacional:", runtime15)


# ==========================================
# C: Resultados anteriores con AbsTol Auto
# ==========================================

print("\nC: BASELINE ABS TOL AUTO")
print("Resultados recuperados de la prueba anterior")

print("Tiempo computacional:", AUTO_RUNTIME)
print("Muestras:", AUTO_SAMPLES)

print(
    "Paso mediano [us]:",
    AUTO_MEDIAN_STEP * 1e6
)


# ==========================================
# D-E: Sensibilidad a AbsTol
# ==========================================

summary = []

for tol in TOLERANCES:

    print("\n" + "=" * 60)

    print(
        f"RESTAURACION CON AbsTol = {tol:.0e}",
        flush=True
    )

    print("=" * 60)

    # Todas las pruebas parten exactamente
    # desde el mismo estado de t = 15 s.

    t, y, state, runtime = simulate(
        duration=1,
        output_times=[15.0, 16.0],
        state=state15,
        abs_tol=tol
    )

    stats = statistics(
        f"AbsTol = {tol:.0e}",
        t,
        runtime
    )

    # ======================================
    # Comparacion energetica
    # ======================================

    soc_final = y[-1, 12]
    energy_final = y[-1, :6]

    soc_error = abs(
        soc_final - soc_ref
    )

    energy_errors = np.abs(
        energy_final - energy_ref
    )

    energy_error = np.max(
        energy_errors
    )

    # ======================================
    # Comparacion computacional
    # ======================================

    speedup = AUTO_RUNTIME / runtime

    sample_reduction = 100 * (
        1 - len(t) / AUTO_SAMPLES
    )

    step_increase = (
        stats["Median_step_us"]
        / (AUTO_MEDIAN_STEP * 1e6)
    )

    # ======================================
    # Resultados individuales
    # ======================================

    print("\nPRECISION NUMERICA")

    print("SOC referencia:", soc_ref)
    print("SOC restaurado:", soc_final)
    print("Error SOC [pu]:", soc_error)

    print("\nEnergias de referencia [kWh]:")
    print(energy_ref)

    print("\nEnergias restauradas [kWh]:")
    print(energy_final)

    print("\nErrores individuales [kWh]:")
    print(energy_errors)

    print(
        "\nError maximo de energia [kWh]:",
        energy_error
    )

    print("\nDESEMPENO COMPUTACIONAL")

    print(
        "Aceleracion respecto a Auto:",
        speedup
    )

    print(
        "Reduccion de muestras [%]:",
        sample_reduction
    )

    print(
        "Incremento del paso mediano:",
        step_increase
    )

    # ======================================
    # Almacenar resultados
    # ======================================

    summary.append({
        "AbsTol": f"{tol:.0e}",
        "Runtime_s": runtime,
        "Samples": len(t),
        "Median_step_us": stats["Median_step_us"],
        "SOC_error": soc_error,
        "Energy_error_kWh": energy_error,
        "Speedup": speedup,
        "Sample_reduction_pct": sample_reduction
    })

    # Resumen acumulado despues de cada prueba.
    # Permite conservar los resultados visibles
    # si la siguiente prueba excede el timeout.

    print("\nRESUMEN PARCIAL")

    print(
        pd.DataFrame(summary).to_string(
            index=False,
            float_format=lambda x: f"{x:.6e}"
        ),
        flush=True
    )


# ==========================================
# Resumen comparativo final
# ==========================================

baseline = {
    "AbsTol": "Auto",
    "Runtime_s": AUTO_RUNTIME,
    "Samples": AUTO_SAMPLES,
    "Median_step_us": AUTO_MEDIAN_STEP * 1e6,
    "SOC_error": 9.841016890277388e-13,
    "Energy_error_kWh": 1.1662242547323329e-8,
    "Speedup": 1.0,
    "Sample_reduction_pct": 0.0
}

df = pd.DataFrame(
    [baseline] + summary
)

print("\n" + "=" * 60)
print("RESUMEN FINAL: SENSIBILIDAD A ABSTOL")
print("=" * 60)

print(
    df.to_string(
        index=False,
        float_format=lambda x: f"{x:.6e}"
    )
)

print("\nREFERENCIA: SIMULACION CONTINUA")

print(
    "Muestras entre 15 y 16 s:",
    stats_a["Samples"]
)

print(
    "Paso mediano [us]:",
    stats_a["Median_step_us"]
)

print("\nFIN DEL DIAGNOSTICO")
