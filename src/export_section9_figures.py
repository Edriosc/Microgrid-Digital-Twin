"""Figuras de resultados del informe: únicamente CSV de campañas terminadas."""
import argparse
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def export(out):
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest = {}
    def read(path):
        return pd.read_csv(ROOT / path)
    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    def save(fig, name, sources, notebook):
        target = out / name
        fig.savefig(target, dpi=300, facecolor="white")
        plt.close(fig)
        manifest[name] = {"sources": {p: digest(ROOT / p) for p in sources},
                          "output_sha256": digest(target), "notebook_reference": notebook}
    a = "results/digital_twin/DT09_campaign/summary.csv"
    b = "results/digital_twin/DT10_campaign/summary.csv"
    d = read(a).query("mode == 'pv_only'").sort_values("requested_s")
    c = read(b).query("mode == 'pv_only'")
    fig, ax = plt.subplots(figsize=(8.2, 3.5), layout="constrained")
    ax.plot(d.requested_s, d.selection_regret_kw, "o--", label="DT-09: continuación con información completa")
    for key, label in [("mpc_continuation", "DT-10: MM/RM"), ("reactive_continuation", "DT-10: MR/RR"), ("pure", "DT-10: MM/RR")]:
        g = c[c.strategy.eq(key)].sort_values("requested_s")
        ax.plot(g.requested_s, g.selection_regret_kw, "o-", label=label)
    ax.axhline(d.always_mpc_regret_kw.iloc[0], ls=":", color="gray", label="Siempre MPC")
    ax.set(xlabel="Escenarios solicitados (0 = nominal)", ylabel="Pérdida de oportunidad [kW]", xticks=[0, 1, 4, 8, 16, 32])
    ax.legend(fontsize=8); ax.grid(alpha=.2)
    save(fig, "perdida_oportunidad.png", [a, b], "notebooks/SUP_01_diseno_y_seleccion.ipynb")

    paths = [f"results/supervisor/{run}/daily_metrics.csv" for run in ("SUP02_pilot", "SUP02_extended")]
    fig, axes = plt.subplots(2, 1, figsize=(9, 4.6), layout="constrained")
    for ax, p, title in zip(axes, paths, ("Campaña piloto", "Campaña ampliada")):
        d = read(p).pivot(index="local_date", columns="policy", values="peak_kw")
        y = d.supervisor - d.mpc
        ax.bar(d.index.str[5:], y, color=np.where(y < -1e-7, "#157f70", np.where(y > 1e-7, "#a44438", "#89939c")))
        ax.axhline(0, color="black", lw=.8)
        ax.set(title=title, ylabel="Supervisor − MPC [kW]")
        ax.tick_params(axis="x", rotation=45, labelsize=8)
    axes[-1].set_xlabel("Fecha local de 2018 (mes-día)")
    save(fig, "diferencias_picos_diarios.png", paths, "notebooks/SUP_02_resultados_energeticos.ipynb")

    paths = [f"results/supervisor/SUP03/2018-11-28/{p}/steps.csv" for p in ("mpc", "supervisor_v2")]
    fig, axes = plt.subplots(3, 1, figsize=(8.7, 6.2), sharex=True, layout="constrained")
    for p, label, color in zip(paths, ("MPC", "Supervisor"), ("#326a9a", "#157f70")):
        d = read(p)
        h = d.time_energy_h.to_numpy()
        for ax, key in zip(axes[:2], ("P_PCC_avg_kW", "P_BESS_avg_kW")):
            ax.step(np.r_[0, h], np.r_[d[key].iloc[0], d[key]], where="pre", label=label, color=color)
        axes[2].plot(np.r_[0, h], np.r_[60, 100*d.SOC_pu], label=label, color=color)
    axes[0].axhline(80, ls="--", color="gray", label="Umbral de 80 kW")
    axes[0].set_ylabel("Potencia PCC [kW]"); axes[1].set_ylabel("Potencia BESS [kW]")
    axes[2].set(ylabel="SOC [%]", xlabel="Hora local [h]", xlim=(0, 24))
    for ax in axes: ax.legend(fontsize=8); ax.grid(alpha=.2)
    save(fig, "validacion_plecs_20181128.png", paths, "notebooks/SUP_03_validacion_PLECS.ipynb")
    (out / "manifest_seccion9.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT / "results/report_figures")
    export(p.parse_args().out)
