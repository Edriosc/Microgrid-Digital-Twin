"""Export reproducible figures for section 4 of the final report.

Existing PNGs are copied byte for byte; the BESS chart is extracted from the
executed notebook. Only the missing sizing figure is rendered from its
canonical CSV. No simulations, notebook execution or modifications to results.
Run: python src/export_report_figures.py
"""
from pathlib import Path
import argparse
import base64
import hashlib
import json
import shutil

ROOT = Path(__file__).resolve().parents[1]
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def export(out, only=None):
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest = {}
    def record(name, source, method, **extra):
        manifest[name] = dict(source=str(source.relative_to(ROOT)),
                              source_sha256=sha256(source),
                              output_sha256=sha256(out / name),
                              method=method, **extra)
    if only in (None, "existing"):
        for name in ("daily_profiles_train.png", "daily_peaks_train.png"):
            source = ROOT / "results/eda" / name
            if not source.read_bytes().startswith(PNG_SIGNATURE):
                raise ValueError(f"Not a PNG: {source}")
            shutil.copyfile(source, out / name)
            record(name, source, "byte-for-byte copy")
        source = ROOT / "notebooks/SUP_01_diseno_y_seleccion.ipynb"
        notebook = json.loads(source.read_text(encoding="utf-8"))
        cells = [c for c in notebook["cells"]
                 if c.get("cell_type") == "code"
                 and "error_quadratic_wh" in "".join(c.get("source", []))
                 and "error_eta95_wh" in "".join(c.get("source", []))
                 and "bess_validation/validation.csv" in "".join(c.get("source", []))]
        if len(cells) != 1:
            raise ValueError("Expected exactly one BESS validation plot cell")
        images = [o["data"]["image/png"] for o in cells[0].get("outputs", [])
                  if "image/png" in o.get("data", {})]
        if len(images) != 1:
            raise ValueError("Expected one saved BESS PNG; execute SUP_01 notebook first")
        blob = base64.b64decode("".join(images[0]))
        if not blob.startswith(PNG_SIGNATURE):
            raise ValueError("Invalid notebook PNG")
        name = "validacion_modelo_bess.png"
        (out / name).write_bytes(blob)
        record(name, source, "extract existing notebook PNG",
               cell_id=cells[0].get("id"))
    if only in (None, "sizing"):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import pandas as pd
        source = ROOT / "results/eda/clipping_summary_train.csv"
        d = pd.read_csv(source).sort_values("threshold_kw")
        cols = ["threshold_kw", "energy_p95_kwh", "energy_max_kwh",
                "power_p95_kw", "power_max_kw"]
        if d.empty or d[cols].isna().any().any():
            raise ValueError("Incomplete sizing data")
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
        for ax, kind, unit in zip(axes, ("power", "energy"), ("kW", "kWh")):
            ax.plot(d.threshold_kw, d[f"{kind}_p95_{unit.lower()}"],
                    "o-", label="Percentil 95")
            ax.plot(d.threshold_kw, d[f"{kind}_max_{unit.lower()}"],
                    "s--", label="Máximo")
            ax.set(xlabel="Umbral [kW]",
                   ylabel=f"Requerimiento [{unit}]",
                   title="Potencia diaria" if kind == "power" else "Energía diaria")
            ax.grid(alpha=.25)
            ax.legend()
        name = "requerimientos_peak_shaving.png"
        fig.savefig(out / name, dpi=300, facecolor="white")
        plt.close(fig)
        record(name, source, "plot canonical CSV")
    manifest_path = out / "manifest_figuras.json"
    previous = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    previous.update(manifest)
    manifest_path.write_text(json.dumps(previous, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    for name in manifest:
        print(f"Exported: {out / name}")
    return manifest

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results/report_figures")
    parser.add_argument("--only", choices=("existing", "sizing"))
    args = parser.parse_args()
    export(args.out, args.only)
