"""Exporta las figuras de la sección 4 en español desde los CSV canónicos.

Conserva las figuras originales del repositorio y reproduce sus datos y tipos
 de gráfico con etiquetas traducidas. No ejecuta simulaciones ni notebooks.
"""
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


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export(out, only=None):
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest = {}

    def save(fig, name, source, original=None):
        target = out / name
        fig.savefig(target, dpi=300, facecolor="white")
        plt.close(fig)
        info = {"source": source.relative_to(ROOT).as_posix(),
                "source_sha256": sha256(source),
                "output_sha256": sha256(target),
                "method": "gráfico reproducido desde CSV con etiquetas en español"}
        if original is not None:
            info.update(original=original.relative_to(ROOT).as_posix(),
                        original_sha256=sha256(original))
        manifest[name] = info

    if only in (None, "existing"):
        source = ROOT / "results/eda/daily_profiles_train.csv"
        d = pd.read_csv(source)
        d = d.loc[d.weekend.astype(str).str.lower().eq("false")].sort_values("minute_of_day")
        cols = ["load_kw", "pv_kw", "net_kw"]
        if len(d) != 96 or d[cols].isna().any().any():
            raise ValueError("Perfil laborable incompleto")
        fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
        for col, label in zip(cols, ("Demanda", "Generación FV", "Demanda neta")):
            ax.plot(d.minute_of_day, d[col], label=label)
        ax.set(xlabel="Hora local (minutos desde medianoche)", ylabel="Potencia [kW]",
               title="Perfiles medios de días laborables (2015–2017)")
        ax.legend()
        save(fig, "daily_profiles_train.png", source, ROOT / "results/eda/daily_profiles_train.png")

        source = ROOT / "results/eda/daily_peaks_train.csv"
        d = pd.read_csv(source)
        fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
        ax.hist(d.peak_kw, bins=30)
        ax.set(xlabel="Pico diario de demanda neta [kW]", ylabel="Número de días",
               title="Días locales completos de entrenamiento (2015–2017)")
        ax.grid(alpha=.35)
        save(fig, "daily_peaks_train.png", source, ROOT / "results/eda/daily_peaks_train.png")

        source = ROOT / "results/bess_validation/validation.csv"
        d = pd.read_csv(source)
        labels = [f"{'Carga' if p < 0 else 'Descarga'} {abs(p):g} kW" for p in d.reference_kw]
        fig, ax = plt.subplots(figsize=(10, 4), layout="constrained")
        x = np.arange(len(d))
        ax.bar(x-.2, d.error_quadratic_wh, width=.4, label="Modelo cuadrático")
        ax.bar(x+.2, d.error_eta95_wh, width=.4, label="Eficiencia constante (95 %)")
        ax.axhline(0, color="black", lw=.7)
        ax.set_xticks(x, labels, rotation=25, ha="right")
        ax.set(xlabel="Ensayo de validación", ylabel="Error de variación de energía [Wh]",
               title="Validación del modelo energético del BESS")
        ax.legend()
        save(fig, "validacion_modelo_bess.png", source,
             ROOT / "notebooks/SUP_01_diseno_y_seleccion.ipynb")

    if only in (None, "sizing"):
        source = ROOT / "results/eda/clipping_summary_train.csv"
        d = pd.read_csv(source).sort_values("threshold_kw")
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
        for ax, kind, unit, title in zip(axes, ("power", "energy"), ("kW", "kWh"),
                                         ("Potencia diaria", "Energía diaria")):
            ax.plot(d.threshold_kw, d[f"{kind}_p95_{unit.lower()}"], "o-", label="Percentil 95")
            ax.plot(d.threshold_kw, d[f"{kind}_max_{unit.lower()}"], "s--", label="Máximo")
            ax.set(xlabel="Umbral de demanda [kW]", ylabel=f"Requerimiento [{unit}]", title=title)
            ax.grid(alpha=.25)
            ax.legend()
        save(fig, "requerimientos_peak_shaving.png", source)

    path = out / "manifest_figuras.json"
    previous = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    previous.update(manifest)
    path.write_text(json.dumps(previous, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    for name in manifest:
        print(f"Exportada: {out / name}")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results/report_figures")
    parser.add_argument("--only", choices=("existing", "sizing"))
    args = parser.parse_args()
    export(args.out, args.only)
