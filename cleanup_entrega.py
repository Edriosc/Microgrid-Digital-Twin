"""Limpieza reversible de la entrega, basada en el inventario del 5/12/2026.
Por defecto solo simula. --apply copia fuera de Git, verifica y luego retira.
No ejecuta simulaciones ni modifica el historial de Git.
"""
import argparse, csv, hashlib, json, os, shutil, subprocess
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

MANIFEST = Path(__file__).with_name("cleanup_candidates.json")
GROUPS = {
    "DT08A_annual": ("days", ("boundaries.csv", "oracles.csv"), 365),
    "DT08B_reduced": ("cases", ("evaluations.csv", "metrics.csv", "paired_differences.csv"), 239),
    "DT09_campaign": ("cases", ("scenarios.csv",), 239),
    "DT10_campaign": ("cases", ("rollouts.csv",), 239),
}
def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def safe(root, rel):
    p = root / rel
    if not p.resolve().is_relative_to(root):
        raise ValueError(f"Ruta fuera del repositorio: {rel}")
    if p.is_symlink() or any(q.is_symlink() for q in p.parents if q != root):
        raise ValueError(f"Ruta simbolica no admitida: {rel}")
    return p

def csv_rows(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        if len(set(header)) != len(header):
            raise ValueError(f"Cabecera ambigua: {path}")
        # Ordenar columnas por nombre para permitir orden distinto en agregado.
        order = sorted(range(len(header)), key=header.__getitem__)
        cnt = Counter()
        for row in reader:
            if len(row) != len(header):
                raise ValueError(f"Fila incompleta: {path}")
            cnt[tuple(row[i] for i in order)] += 1
        return tuple(header[i] for i in order), cnt

def check_group(root, group):
    branch, files, expected = GROUPS[group]
    base = root / "results/digital_twin" / group
    dirs = sorted(x for x in (base / branch).iterdir() if x.is_dir())
    if len(dirs) != expected or not all((x/"complete.json").is_file() for x in dirs):
        return False, f"{len(dirs)}/{expected} checkpoints completos"
    for fname in files:
        header, aggregate = csv_rows(base/fname)
        parts = Counter()
        for directory in dirs:
            h, c = csv_rows(directory/fname)
            if h != header:
                return False, f"Cabecera distinta en {directory/fname}"
            parts.update(c)
        if aggregate != parts:
            return False, f"Contenido distinto: {fname} (agregado {sum(aggregate.values())}, partes {sum(parts.values())})"
    return True, "Todos los registros CSV coinciden con los agregados"

def verify_required(root):
    required = [
        "plecs/Micro-grid.plecs", "src/experiments.py", "src/supervisor.py",
        "src/supervisor_plecs.py", "src/supervisor_experiments.py",
        "src/supervisor_sensitivity.py",
        "data/Data Files/BuildingLoad/RadyHall.csv",
        "data/Data Files/PVGenerator/SDSC_PV.csv",
        "results/eda/clean_15min.csv",
        "results/forecast/residuals/residual_library.npz",
        "results/forecast/adaptive_validation/forecast_report.json",
        "results/digital_twin/DT08A_annual/boundaries.csv",
        "results/digital_twin/DT09_campaign/decisions.csv",
        "results/digital_twin/DT10_campaign/decisions.csv",
        "results/digital_twin/DT10_campaign/samples.csv",
        "results/supervisor/SUP02_pilot/daily_metrics.csv",
        "results/supervisor/SUP02_extended/daily_metrics.csv",
        "results/supervisor/SUP03/2018-11-28/mpc/steps.csv",
        "results/supervisor/SUP03/2018-11-28/supervisor_v2/steps.csv",
        "results/supervisor/SENS01/summary.csv",
    ]
    missing = [x for x in required if not (root/x).is_file()]
    if missing:
        raise RuntimeError("No se modifica nada; faltan archivos esenciales:\n"+"\n".join(missing))

def restore(root, archive):
    archive = archive.resolve()
    if archive.is_relative_to(root):
        raise ValueError("El respaldo debe estar fuera del repositorio")
    records=json.loads((archive/"manifest.json").read_text(encoding="utf-8"))
    for r in records:
        original=safe(root,r["path"])
        backup=safe(archive/"files",r["path"])
        if not backup.is_file() or sha(backup)!=r["sha256"]:
            raise RuntimeError(f"Respaldo invalido: {r['path']}")
        if original.exists() and sha(original)!=r["sha256"]:
            raise RuntimeError(f"No se sobrescribira un archivo diferente: {r['path']}")
    for r in records:
        original=safe(root,r["path"])
        if not original.exists():
            original.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(archive/"files"/r["path"], original)
    print(f"Restaurados/verificados {len(records)} archivos.")

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true",help="Archivar y retirar; sin este argumento solo simula")
    parser.add_argument("--restore",type=Path,help="Restaurar desde el respaldo externo sin sobrescribir archivos diferentes")
    parser.add_argument("--keep-data",action="store_true",help="Conservar todos los datos UCSD")
    parser.add_argument("--keep-checkpoints",action="store_true",help="Conservar checkpoints DT para reanudar campañas")
    args=parser.parse_args()
    if args.apply and args.restore:
        parser.error("--apply y --restore son incompatibles")
    root=Path.cwd().resolve()
    top=Path(subprocess.check_output(["git","rev-parse","--show-toplevel"],text=True).strip()).resolve()
    if top!=root:
        raise RuntimeError("Ejecutar desde la raiz del repositorio Git")
    if args.restore:
        restore(root,args.restore)
        return
    verify_required(root)
    candidates=json.loads(MANIFEST.read_text(encoding="utf-8"))
    # No eliminar un checkpoint parcial: todos deben estar presentes y ser iguales
    # a los agregados. Si uno cambió de tamaño, conservar el grupo completo.
    group_ok={}
    for name in GROUPS:
        if args.keep_checkpoints:
            group_ok[name]=False
            continue
        subset=[r for r in candidates if r["category"]=="checkpoints_dt" and r["path"].split("/")[2]==name]
        try:
            unchanged=all(safe(root,r["path"]).is_file() and safe(root,r["path"]).stat().st_size==r["size_bytes"] for r in subset)
            ok,reason=check_group(root,name) if unchanged else (False,"Inventario de checkpoints cambio")
        except (OSError,ValueError,StopIteration) as exc:
            ok,reason=False,str(exc)
        group_ok[name]=ok
        print(f"{name}: {'ARCHIVAR' if ok else 'CONSERVAR'} — {reason}",flush=True)

    plan, skipped=[], []
    for r in candidates:
        rel, category=r["path"],r["category"]
        path=safe(root,rel)
        reason=None
        if category=="datos_ucsd_no_usados" and args.keep_data:
            reason="--keep-data"
        elif category=="checkpoints_dt" and not group_ok[rel.split("/")[2]]:
            reason="Grupo no verificado o excluido"
        elif not path.is_file():
            reason="No existe"
        elif path.stat().st_size!=r["size_bytes"]:
            reason="Tamano cambiado desde inventario"
        elif r["compare_to"]:
            other=safe(root,r["compare_to"])
            if not other.is_file() or path.stat().st_size!=other.stat().st_size or sha(path)!=sha(other):
                reason="No identico byte a byte a "+r["compare_to"]
        elif category=="instalador_aplicado":
            # Verificar el parche en la copia local.
            src=(root/"src/experiments.py").read_text(encoding="utf-8")
            if "supervisor=False" not in src and "supervisor = False" not in src:
                reason="No se confirma aplicacion del parche"
        elif category=="intento_fallido_sup03":
            status=root/"results/supervisor/SUP03/2018-11-28/supervisor/status.json"
            try:
                if json.loads(status.read_text(encoding="utf-8"))["state"]!="failed":
                    reason="No se confirma estado failed"
            except (OSError,ValueError,KeyError):
                reason="No se confirma estado failed"
        if reason:
            skipped.append({**r,"reason":reason})
        else:
            plan.append({**r,"sha256":sha(path)})

    stats=defaultdict(lambda:[0,0])
    for r in plan:
        v=stats[r["category"]];v[0]+=1;v[1]+=r["size_bytes"]
    print("\nCategoria                      Archivos      MiB")
    for k,(n,b) in sorted(stats.items()):
        print(f"{k:30} {n:8d} {b/2**20:9.2f}")
    total=sum(r["size_bytes"] for r in plan)
    print(f"TOTAL: {len(plan)} archivos, {total/2**20:.2f} MiB. Conservados/omitidos: {len(skipped)} candidatos.")
    report=root.parent/(root.name+"_cleanup_preview.json")
    report.write_text(json.dumps({"archive":plan,"skip":skipped},ensure_ascii=False,indent=2),encoding="utf-8")
    print("Detalle:", report)
    if not args.apply or not plan:
        print("No se ha retirado ningun archivo del repositorio.")
        return
    archive=root.parent/(root.name+"_respaldo_"+datetime.now().strftime("%Y%m%d_%H%M%S"))
    if archive.resolve().is_relative_to(root):
        raise ValueError("Respaldo dentro del repositorio")
    archive.mkdir(exist_ok=False)
    backup_root=archive/"files"; backup_root.mkdir()
    # Copiar TODOS los archivos y verificar antes de retirar ninguno.
    for r in plan:
        original=safe(root,r["path"])
        backup=safe(backup_root,r["path"])
        backup.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(original,backup)
        if sha(backup)!=r["sha256"]:
            raise RuntimeError(f"Fallo de copia; no se retiran archivos: {r['path']}")
    (archive/"manifest.json").write_text(json.dumps(plan,ensure_ascii=False,indent=2),encoding="utf-8")
    (archive/"skipped.json").write_text(json.dumps(skipped,ensure_ascii=False,indent=2),encoding="utf-8")
    # Comprobar nuevamente que no hay cambios desde la planificación.
    for r in plan:
        if sha(safe(root,r["path"]))!=r["sha256"]:
            raise RuntimeError(f"Cambio durante el respaldo; no se retira nada: {r['path']}")
    for r in plan:
        safe(root,r["path"]).unlink()
    # Eliminar únicamente directorios vacíos de los archivos retirados.
    parents={q for r in plan for q in (root/r["path"]).parents if q!=root and q.is_relative_to(root)}
    for q in sorted(parents,key=lambda p:len(p.parts),reverse=True):
        try: q.rmdir()
        except OSError: pass
    verify_required(root)
    print("\nRespaldo verificado:",archive)
    print("Limpieza completada. No se ha hecho git add, commit ni push.")
    print(f'Restaurar: python "{Path(__file__).name}" --restore "{archive}"')
if __name__=="__main__":
    main()
