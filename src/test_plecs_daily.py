"""RPC-07: daily zero-dispatch regression against the validated historical CSV."""
import csv
import io
import shutil
import subprocess
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np

from plecs_interface import PlecsInterface, CHANNELS, TS_SIM, DT_H

ROOT = Path(__file__).resolve().parents[1]
BASELINE_COMMIT = "ea44d4aa2ccd7d2391413f95408567541be5487c"
BASELINE_PATH = "plecs/energy_monitoring.csv"
N = 96
TIMES = np.arange(N + 1) * TS_SIM
ENERGY_COLUMNS = CHANNELS[:13]
# Provisional engineering regression limits, not integration tolerances.
LIMITS = np.array([0.01]*6 + [0.01]*5 + [1e-6, 1e-5])


def load_baseline(root):
    try:
        raw = subprocess.check_output(
            ["git", "show", f"{BASELINE_COMMIT}:{BASELINE_PATH}"],
            cwd=root,
        )
    except subprocess.CalledProcessError as e:
        raise RuntimeError("Historical baseline unavailable. Check the local Git history before running PLECS.") from e
    baseline = np.loadtxt(io.StringIO(raw.decode("utf-8-sig")), delimiter=",")
    if baseline.shape != (97, 14) or not np.isfinite(baseline).all():
        raise RuntimeError(f"Invalid baseline shape/data: {baseline.shape}")
    if not np.allclose(baseline[:, 0], TIMES, atol=1e-8, rtol=0):
        raise RuntimeError("Invalid baseline time grid")
    return raw, baseline


def evaluate(actual, baseline):
    if actual.shape != (97, 14) or not np.isfinite(actual).all():
        raise RuntimeError("Invalid daily data")
    if not np.allclose(actual[:, 0], TIMES, atol=1e-8, rtol=0):
        raise RuntimeError("Invalid daily time grid")
    y = actual[:, 1:]
    errors = np.max(np.abs(y - baseline[:, 1:]), axis=0)
    delta = np.diff(y[:, :6], axis=0)
    expected_p = np.column_stack((delta[:, 0]-delta[:, 1], delta[:, 2],
                                  delta[:, 3]-delta[:, 4], delta[:, 5])) / DT_H
    avg_error = float(np.max(np.abs(expected_p - y[1:, 6:10])))
    expected_peak = np.maximum.accumulate(np.maximum(y[:, 6], 0.0))
    peak_error = float(np.max(np.abs(expected_peak - y[:, 10])))
    residual = y[:, 0]-y[:, 1]+y[:, 2]+y[:, 3]-y[:, 4]-y[:, 5]
    residual_formula_error = float(np.max(np.abs(residual-y[:, 11])))
    nonnegative = y[:, [0, 1, 3, 4, 5]]
    checks = {
        "historical_regression": bool(np.all(errors <= LIMITS)),
        "soc_limits_at_samples": bool(np.all((y[:, 12] >= 0.2-1e-6) & (y[:, 12] <= 0.9+1e-6))),
        "initial_soc": bool(abs(y[0, 12]-0.6) <= 1e-6),
        "initial_energy": bool(np.max(np.abs(y[0, :6])) <= 1e-6),
        "nonnegative_monotonic_energies": bool(np.min(nonnegative) >= -1e-6 and np.min(np.diff(nonnegative, axis=0)) >= -1e-6),
        "average_power": avg_error <= 1e-6,
        "peak": peak_error <= 1e-6,
        "energy_balance_formula": residual_formula_error <= 1e-6,
        "energy_balance_residual": bool(np.max(np.abs(y[:, 11])) <= 1e-6),
    }
    return errors, checks, avg_error, peak_error, residual_formula_error


def main():
    raw, baseline = load_baseline(ROOT)
    folder = ROOT / "results" / "rpc_interface" / ("daily_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    folder.mkdir(parents=True)
    (folder / "baseline.csv").write_bytes(raw)
    local_csv = ROOT / BASELINE_PATH
    if local_csv.is_file():
        shutil.copy2(local_csv, folder / "energy_monitoring_before.csv")
    print(f"Baseline: {BASELINE_COMMIT}\nResults: {folder}", flush=True)
    samples = []
    runtimes = []
    tic = perf_counter()
    with PlecsInterface() as plant, (folder / "daily_steps.csv").open("w", newline="", encoding="utf-8") as f:
        plant.reset()
        writer = None
        for k in range(N):
            print(f"Paso {k+1:02d}/{N} | P_ref = 0 kW", flush=True)
            step = plant.step(0.0)
            if k == 0:
                samples.append([step.start_s] + [step.initial[c] for c in ENERGY_COLUMNS])
                np.savetxt(folder / "initial_sample.csv", np.asarray(samples), delimiter=",", header="time_s,"+",".join(ENERGY_COLUMNS), comments="")
            samples.append([step.stop_s] + [step.final[c] for c in ENERGY_COLUMNS])
            row = step.as_record()
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            runtimes.append(step.runtime_rpc_s)
            print(f"  t={step.stop_s:.0f} s | h={step.stop_energy_h:.2f} | SOC={step.final['SOC_pu']:.9f} | P_PCC={step.final['P_PCC_avg_kW']:.3f} kW | RPC={step.runtime_rpc_s:.2f} s", flush=True)
    actual = np.asarray(samples)
    np.savetxt(folder / "daily_energy.csv", actual, delimiter=",", header="time_s,"+",".join(ENERGY_COLUMNS), comments="")
    errors, checks, avg_error, peak_error, residual_formula_error = evaluate(actual, baseline)
    with (folder / "comparison.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["signal", "baseline_final", "rpc_final", "max_error", "limit", "ok"])
        print("\nCOMPARACION DIARIA")
        for i, name in enumerate(ENERGY_COLUMNS):
            writer.writerow([name, baseline[-1, i+1], actual[-1, i+1], errors[i], LIMITS[i], errors[i] <= LIMITS[i]])
            print(f"{name:22s} baseline={baseline[-1,i+1]:.9g} RPC={actual[-1,i+1]:.9g} max_error={errors[i]:.3e} limit={LIMITS[i]:.1e}")
    print("\nVERIFICACIONES")
    for name, ok in checks.items():
        print(f"{name}: {ok}")
    total = sum(runtimes)
    metrics = {
        "rpc_total_s": total, "wall_total_s": perf_counter()-tic,
        "rpc_mean_s": float(np.mean(runtimes)), "rpc_max_s": max(runtimes),
        "avg_power_error_kW": avg_error, "peak_error_kW": peak_error,
        "balance_formula_error_kWh": residual_formula_error,
        "max_residual_kWh": float(np.max(np.abs(actual[:,12]))),
        "approved": all(checks.values()), **checks,
    }
    with (folder / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(metrics)); w.writeheader(); w.writerow(metrics)
    print(f"RPC total: {total:.3f} s ({total/60:.2f} min)")
    print(f"RPC mean: {metrics['rpc_mean_s']:.3f} s | max: {metrics['rpc_max_s']:.3f} s")
    print("RPC-07: APROBADA" if metrics["approved"] else "RPC-07: REQUIERE REVISION")
    print(f"Results: {folder}")
    return 0 if metrics["approved"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
