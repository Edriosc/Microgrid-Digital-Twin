"""Prueba funcional corta de PlecsInterface sobre el modelo PLECS abierto."""
import csv
from pathlib import Path

from plecs_interface import PlecsInterface

REFERENCES = [0.0, 10.0, -10.0, 0.0]
EXPECTED_SOC = [0.5999987720446904, 0.5748522143163372,
                0.5996798313765654, 0.59968592997917]
EXPECTED_BESS = [-0.00029843659007848435, 9.998402441752088,
                 -9.995032994362054, -0.0015996260668718065]
EXPECTED_PCC = [39.11706545930309, 29.065814971100195,
                48.90919572702482, 39.66675533911162]


def main():
    folder = Path(__file__).resolve().parents[1] / "results" / "rpc_interface"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "smoke_test.csv"
    records = []
    checks = []
    with PlecsInterface() as plant:
        plant.reset()
        assert plant.time_s == 0 and plant.observation is None
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = None
            for k, p in enumerate(REFERENCES):
                print(f"\nPaso {k+1}: P_ref = {p:+.1f} kW", flush=True)
                step = plant.step(p)
                row = step.as_record()
                obs = plant.observation
                assert obs == step.final
                assert plant.time_s == step.stop_s == 15.0 * (k+1)
                ok = (
                    abs(obs["SOC_pu"] - EXPECTED_SOC[k]) <= 1e-5
                    and abs(obs["P_BESS_avg_kW"] - EXPECTED_BESS[k]) <= 1e-2
                    and abs(obs["P_PCC_avg_kW"] - EXPECTED_PCC[k]) <= 1e-2
                    and 0.2 - 1e-6 <= obs["SOC_pu"] <= 0.9 + 1e-6
                    and abs(obs["E_residual_kWh"]) <= 1e-6
                )
                checks.append(ok)
                row["baseline_ok"] = ok
                records.append(row)
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
                print(f"t={plant.time_s:.1f} s | SOC={obs['SOC_pu']:.9f}")
                print(f"P_BESS={obs['P_BESS_avg_kW']:.6f} kW | P_PCC={obs['P_PCC_avg_kW']:.6f} kW")
                print(f"RPC={step.runtime_rpc_s:.3f} s | Baseline OK={ok}", flush=True)
    total = sum(r["runtime_rpc_s"] for r in records)
    print(f"\nTiempo RPC acumulado: {total:.3f} s")
    print(f"Extrapolacion diaria: {total / len(records) * 96 / 60:.2f} min")
    print("INTERFAZ: APROBADA" if all(checks) else "INTERFAZ: REQUIERE REVISION")
    print(f"Resultados: {path}")
    return 0 if all(checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
