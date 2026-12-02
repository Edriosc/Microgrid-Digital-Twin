
import xmlrpc.client
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from time import perf_counter
from pathlib import Path


# ==========================================
# Configuracion
# ==========================================

proxy = xmlrpc.client.ServerProxy(
    "http://localhost:1080"
)

MODEL = "Micro-grid"
TIMEOUT = 120.0

TS = 15.0
WINDOW = 0.2
OUTPUT_DT = 50e-6

N_SIGNALS = 20

RESULTS_DIR = (
    Path(__file__).resolve().parents[1]
    / "results"
    / "rpc_convergence"
)

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

CONFIGS = {
    "candidate": {
        "AbsTol": 1e-4,
        "RelTol": 1e-5,
        "MaxStep": 0.02
    },

    "fine": {
        "AbsTol": 1e-6,
        "RelTol": 1e-6,
        "MaxStep": 1e-4
    },

    "finer": {
        "AbsTol": 1e-7,
        "RelTol": 1e-7,
        "MaxStep": 5e-5
    }
}

SIGNALS = [
    "Va_bus_V",
    "Vb_bus_V",
    "Vc_bus_V",
    "I_BESS_d_A",
    "I_BESS_q_A",
    "P_BESS_W",
    "V_DC_BESS_V"
]

# Criterios preliminares de comparacion.
# Error absoluto maximo por variable.

LIMITS = np.array([
    1.0,    # Va [V]
    1.0,    # Vb [V]
    1.0,    # Vc [V]
    1.0,    # Id [A]
    1.0,    # Iq [A]
    100.0,  # P [W]
    1.0     # Vdc [V]
])


# ==========================================
# Funcion de simulacion
# ==========================================

def simulate(
    duration,
    p_ref_kw,
    configuration,
    state=None,
    output_dt=None
):

    start = (
        0.0 if state is None
        else float(state["StopTime"])
    )

    stop = start + duration

    if output_dt is None:

        output_times = [start, stop]

    else:

        n = int(
            round(duration / output_dt)
        )

        output_times = np.linspace(
            start,
            stop,
            n + 1
        ).tolist()

    solver_opts = {
        "Solver": "radau",
        "TimeSpan": float(duration),
        "Timeout": TIMEOUT,
        "OutputTimes": output_times,
        "OutputTimesOption": "specified"
    }

    solver_opts.update(
        CONFIGS[configuration]
    )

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
        f"[{configuration}] "
        f"{start:.3f} - {stop:.3f} s | "
        f"P_ref = {p_ref_kw:+.1f} kW",
        flush=True
    )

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

    assert y.shape == (
        len(output_times),
        N_SIGNALS
    ), f"Dimensiones inesperadas: {y.shape}"

    assert np.all(np.isfinite(y))

    assert np.allclose(
        t,
        output_times,
        atol=1e-8,
        rtol=0
    )

    assert np.isclose(
        final_state["StopTime"],
        stop,
        atol=1e-8,
        rtol=0
    )

    print(
        f"Tiempo computacional: "
        f"{elapsed:.3f} s",
        flush=True
    )

    return t, y, final_state, elapsed


# ==========================================
# Generacion de estados iniciales
# ==========================================

print("\nGENERACION DE ESTADOS")

# Estado previo al inicio de descarga.

_, _, state15, _ = simulate(
    duration=TS,
    p_ref_kw=0.0,
    configuration="candidate"
)

# Estado previo a la inversion de potencia.

_, _, state30, _ = simulate(
    duration=TS,
    p_ref_kw=10.0,
    configuration="candidate",
    state=state15
)


# ==========================================
# Comparacion de soluciones
# ==========================================

def compare_signals(y_test, y_ref):

    errors = y_test - y_ref

    max_error = np.max(
        np.abs(errors),
        axis=0
    )

    rmse = np.sqrt(
        np.mean(errors**2, axis=0)
    )

    return max_error, rmse


# ==========================================
# Prueba de convergencia
# ==========================================

def convergence_test(
    name,
    initial_state,
    p_ref_kw
):

    print("\n" + "=" * 65)
    print(name)
    print("=" * 65)

    results = {}

    for config in CONFIGS:

        t, y, _, runtime = simulate(
            duration=WINDOW,
            p_ref_kw=p_ref_kw,
            configuration=config,
            state=initial_state,
            output_dt=OUTPUT_DT
        )

        results[config] = {
            "t": t - t[0],
            "y": y[:, 13:20],
            "runtime": runtime
        }

    t = results["finer"]["t"]

    y_candidate = results["candidate"]["y"]
    y_fine = results["fine"]["y"]
    y_finer = results["finer"]["y"]

    assert np.allclose(
        results["candidate"]["t"], t
    )

    assert np.allclose(
        results["fine"]["t"], t
    )

    # Verificar convergencia de la referencia.

    error_ref, rmse_ref = compare_signals(
        y_fine,
        y_finer
    )

    # Comparar configuracion candidata
    # contra la referencia mas fina.

    error_candidate, rmse_candidate = (
        compare_signals(
            y_candidate,
            y_finer
        )
    )

    # La discrepancia entre referencias debe
    # ocupar como maximo el 10% del margen
    # de error permitido a la candidata.

    reference_ok = np.all(
        error_ref <= 0.1 * LIMITS
    )

    candidate_ok = np.all(
        error_candidate <= LIMITS
    )

    df = pd.DataFrame({
        "Signal": SIGNALS,
        "Reference_error": error_ref,
        "Reference_RMSE": rmse_ref,
        "Candidate_error": error_candidate,
        "Candidate_RMSE": rmse_candidate,
        "Limit": LIMITS,
        "Reference_ok": (
            error_ref <= 0.1 * LIMITS
        ),
        "Candidate_ok": (
            error_candidate <= LIMITS
        )
    })

    print("\nCOMPARACION NUMERICA")

    print(
        df.to_string(
            index=False,
            float_format=lambda x: f"{x:.6e}"
        )
    )

    df.to_csv(
        RESULTS_DIR / f"{name}_errors.csv",
        index=False
    )

    # Guardar las formas de onda.

    waveforms = {
        "time_s": t
    }

    for config, result in results.items():

        for i, signal in enumerate(SIGNALS):

            waveforms[
                f"{config}_{signal}"
            ] = result["y"][:, i]

    pd.DataFrame(waveforms).to_csv(
        RESULTS_DIR / f"{name}_waveforms.csv",
        index=False
    )

    # ======================================
    # Graficos
    # ======================================

    fig, axes = plt.subplots(
        4,
        2,
        figsize=(14, 12),
        sharex=True
    )

    axes = axes.ravel()

    for i, signal in enumerate(SIGNALS):

        ax = axes[i]

        ax.plot(
            t * 1000,
            y_finer[:, i],
            label="Referencia fina",
            linewidth=1.5
        )

        ax.plot(
            t * 1000,
            y_candidate[:, i],
            "--",
            label="Candidata",
            linewidth=1
        )

        ax.set_title(signal)
        ax.set_xlabel("Tiempo relativo [ms]")
        ax.grid(True)
        ax.legend()

    axes[-1].set_visible(False)

    fig.suptitle(name)
    fig.tight_layout()

    fig.savefig(
        RESULTS_DIR / f"{name}.png",
        dpi=180
    )

    plt.close(fig)

    # Graficos de errores absolutos.

    fig, axes = plt.subplots(
        4,
        2,
        figsize=(14, 12),
        sharex=True
    )

    axes = axes.ravel()

    for i, signal in enumerate(SIGNALS):

        ax = axes[i]

        ax.plot(
            t * 1000,
            np.abs(
                y_candidate[:, i]
                - y_finer[:, i]
            ),
            label="Error candidata"
        )

        ax.plot(
            t * 1000,
            np.abs(
                y_fine[:, i]
                - y_finer[:, i]
            ),
            "--",
            label="Error referencia"
        )

        ax.axhline(
            LIMITS[i],
            linestyle=":",
            label="Limite"
        )

        ax.set_title(signal)
        ax.set_xlabel("Tiempo relativo [ms]")
        ax.grid(True)
        ax.legend()

    axes[-1].set_visible(False)

    fig.suptitle(
        f"Errores absolutos: {name}"
    )

    fig.tight_layout()

    fig.savefig(
        RESULTS_DIR / f"{name}_error.png",
        dpi=180
    )

    plt.close(fig)

    # ======================================
    # Resultado
    # ======================================

    print("\nVERIFICACIONES")

    print(
        "Referencia suficientemente convergida:",
        reference_ok
    )

    print(
        "Configuracion candidata correcta:",
        candidate_ok
    )

    approved = reference_ok and candidate_ok

    print(
        "RESULTADO:",
        "APROBADA" if approved
        else "REQUIERE REVISION"
    )

    return {
        "Test": name,
        "Reference_ok": reference_ok,
        "Candidate_ok": candidate_ok,
        "Approved": approved,

        "Runtime_candidate_s":
            results["candidate"]["runtime"],

        "Runtime_fine_s":
            results["fine"]["runtime"],

        "Runtime_finer_s":
            results["finer"]["runtime"]
    }


# ==========================================
# Ejecucion
# ==========================================

summary = []

summary.append(
    convergence_test(
        name="discharge_0_to_10",
        initial_state=state15,
        p_ref_kw=10.0
    )
)

summary.append(
    convergence_test(
        name="reversal_10_to_minus10",
        initial_state=state30,
        p_ref_kw=-10.0
    )
)

df_summary = pd.DataFrame(summary)

df_summary.to_csv(
    RESULTS_DIR / "summary.csv",
    index=False
)

print("\n" + "=" * 65)
print("RESUMEN RPC-06b")
print("=" * 65)

print(
    df_summary.to_string(index=False)
)

if df_summary["Approved"].all():

    print("\nRPC-06b: APROBADA")

else:

    print("\nRPC-06b: REQUIERE REVISION")

print("\nResultados guardados en:")
print(RESULTS_DIR)
