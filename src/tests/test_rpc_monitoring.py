
import xmlrpc.client
import numpy as np
import pandas as pd
from time import perf_counter

proxy = xmlrpc.client.ServerProxy(
    "http://localhost:1080"
)

model = "Micro-grid"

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
# Configuracion de simulacion
# ==========================================

output_times = [0, 15, 30, 45, 60]

opts = {
    "OutputFormat": "Plain",
    "SolverOpts": {
        "StartTime": 0.0,
        "TimeSpan": 60.0,
        "OutputTimes": output_times,
        "OutputTimesOption": "specified"
    }
}

# ==========================================
# Ejecucion
# ==========================================

print("Iniciando simulacion...")

start = perf_counter()

result = proxy.plecs.simulate(model, opts)

elapsed = perf_counter() - start

t = np.asarray(result["Time"], dtype=float)
raw = np.asarray(result["Values"], dtype=float)

print("\nDimensiones originales:", raw.shape)

y = raw.T

print("Dimensiones transpuestas:", y.shape)
print("Duracion computacional:", elapsed, "s")

assert y.shape == (5, 13), (
    f"Dimensiones inesperadas: {y.shape}"
)

assert t.shape == (5,)
assert np.allclose(t, output_times)
assert np.all(np.isfinite(y))

# ==========================================
# Organizacion de resultados
# ==========================================

df = pd.DataFrame(y, columns=COLUMNS)
df.insert(0, "time_s", t)

print("\nRESULTADOS RPC")
print(df.to_string(index=False))

# ==========================================
# Verificacion de Energy Monitoring
# ==========================================

dt_h = 0.25

energies = df[
    COLUMNS[:6]
].to_numpy()

delta = np.diff(energies, axis=0)

p_expected = np.column_stack([
    (delta[:, 0] - delta[:, 1]) / dt_h,
    delta[:, 2] / dt_h,
    (delta[:, 3] - delta[:, 4]) / dt_h,
    delta[:, 5] / dt_h
])

p_measured = df[
    COLUMNS[6:10]
].to_numpy()[1:]

power_error = np.max(
    np.abs(p_expected - p_measured)
)

peak_expected = np.maximum.accumulate(
    np.maximum(df["P_PCC_avg_kW"], 0)
)

peak_error = np.max(np.abs(
    peak_expected - df["P_peak_kW"]
))

residual_expected = (
    energies[:, 0]
    - energies[:, 1]
    + energies[:, 2]
    + energies[:, 3]
    - energies[:, 4]
    - energies[:, 5]
)

residual_error = np.max(np.abs(
    residual_expected - df["E_residual_kWh"]
))

soc = df["SOC_pu"].to_numpy()

soc_ok = np.all(
    (soc >= 0.2) & (soc <= 0.9)
)

# ==========================================
# Resultados
# ==========================================

print("\nVERIFICACIONES")

print("Error promedios [kW]:", power_error)
print("Error peak [kW]:", peak_error)
print("Error balance [kWh]:", residual_error)

print(
    "Residuo maximo [kWh]:",
    np.max(np.abs(residual_expected))
)

print("SOC inicial:", soc[0])
print("SOC final:", soc[-1])
print("SOC dentro de limites:", soc_ok)

state = proxy.plecs.get(
    model, "SystemState"
)

print("Tiempo final:", state["StopTime"])

approved = all([
    power_error < 1e-6,
    peak_error < 1e-6,
    residual_error < 1e-6,
    soc_ok,
    np.isclose(state["StopTime"], 60.0)
])

if approved:
    print("\nRPC-03: APROBADA")
else:
    print("\nRPC-03: REQUIERE REVISION")
