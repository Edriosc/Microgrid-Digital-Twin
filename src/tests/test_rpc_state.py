
import xmlrpc.client
import numpy as np

proxy = xmlrpc.client.ServerProxy(
    "http://localhost:1080"
)

model = "RPC_State_Test"
ATOL = 1e-6


def simulate(duration, state=None):

    start = (
        0.0 if state is None
        else float(state["StopTime"])
    )

    output_times = np.arange(
        start,
        start + duration + 1,
        1.0
    )

    solver_opts = {
        "TimeSpan": float(duration),
        "OutputTimes": output_times.tolist(),
        "OutputTimesOption": "specified"
    }

    if state is None:
        solver_opts["StartTime"] = start
    else:
        solver_opts["InitialSystemState"] = state

    opts = {
        "OutputFormat": "Plain",
        "SolverOpts": solver_opts
    }

    result = proxy.plecs.simulate(model, opts)

    final_state = proxy.plecs.get(
        model, "SystemState"
    )

    t = np.asarray(result["Time"], dtype=float)

    # PLECS entrega (senales, muestras).
    # Transponer a (muestras, senales).
    y = np.asarray(
        result["Values"], dtype=float
    ).T

    assert t.size > 0, "Time vacio"
    assert y.shape == (len(t), 4), (
        f"Dimensiones incorrectas: {y.shape}"
    )

    assert np.all(np.isfinite(y))

    assert np.allclose(
        t, output_times, atol=ATOL, rtol=0
    )

    assert np.isclose(
        final_state["StopTime"],
        start + duration,
        atol=ATOL,
        rtol=0
    )

    return t, y, final_state


# ==========================================
# Experimento A: simulacion continua
# ==========================================

print("\nSIMULACION CONTINUA")

t_cont, y_cont, state_cont = simulate(30)

print("Tiempo final:", state_cont["StopTime"])
print("Dimensiones:", y_cont.shape)
print("Salida final:", y_cont[-1])


# ==========================================
# Experimento B: simulacion segmentada
# ==========================================

print("\nPRIMER SEGMENTO")

t1, y1, state1 = simulate(15)

print("Tiempo final:", state1["StopTime"])
print("Dimensiones:", y1.shape)
print("Salida final:", y1[-1])


print("\nSEGUNDO SEGMENTO")

t2, y2, state2 = simulate(
    duration=15,
    state=state1
)

print("Tiempo final:", state2["StopTime"])
print("Dimensiones:", y2.shape)
print("Salida inicial:", y2[0])
print("Salida final:", y2[-1])


# ==========================================
# Continuidad en la frontera
# ==========================================

boundary_error = np.abs(y1[-1] - y2[0])

boundary_ok = np.allclose(
    y1[-1],
    y2[0],
    atol=ATOL,
    rtol=0
)

print("\nFRONTERA t = 15 s")
print("Fin segmento 1:", y1[-1])
print("Inicio segmento 2:", y2[0])
print("Error:", boundary_error)
print("Continuidad:", boundary_ok)


# ==========================================
# Reconstruccion de trayectoria
# ==========================================

t_seg = np.concatenate((t1, t2[1:]))

y_seg = np.concatenate(
    (y1, y2[1:]),
    axis=0
)

time_ok = (
    t_cont.shape == t_seg.shape
    and np.allclose(
        t_cont, t_seg, atol=ATOL, rtol=0
    )
)

assert time_ok, "Trayectorias temporales distintas"
assert y_cont.shape == y_seg.shape


# ==========================================
# Comparacion de trayectorias
# ==========================================

errors = np.abs(y_cont - y_seg)

max_errors = np.max(errors, axis=0)
rmse = np.sqrt(np.mean(errors**2, axis=0))

names = ["Integrator", "ZOH", "Delay", "Clock"]

print("\nCOMPARACION DE TRAYECTORIAS")

for name, maximum, rms in zip(
    names, max_errors, rmse
):
    print(
        f"{name:12s} | "
        f"Max error: {maximum:.8e} | "
        f"RMSE: {rms:.8e}"
    )


# ==========================================
# Comparacion con solucion teorica
# ==========================================

x = t_cont
zoh = 5 * np.floor((t_cont + ATOL) / 5)
delay = np.maximum(zoh - 5, 0)

y_theory = np.column_stack(
    (x, zoh, delay, t_cont)
)

theory_ok = np.allclose(
    y_cont, y_theory, atol=ATOL, rtol=0
)

trajectory_ok = np.allclose(
    y_cont, y_seg, atol=ATOL, rtol=0
)


# ==========================================
# Resultado final
# ==========================================

print("\nRESUMEN")

print("Continuidad temporal:", time_ok)
print("Continuidad de frontera:", boundary_ok)
print("Equivalencia de trayectorias:", trajectory_ok)
print("Concordancia teorica:", theory_ok)

approved = all([
    time_ok,
    boundary_ok,
    trajectory_ok,
    theory_ok
])

if approved:
    print("\nRPC-02: APROBADA")
else:
    print("\nRPC-02: REQUIERE REVISION")
