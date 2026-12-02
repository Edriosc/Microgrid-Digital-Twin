"""BESS-03: validate frozen quadratic loss model on unseen power levels.
Run from repository root: python src/tests/validate_bess_model.py
No PLECS calls. Read completed BESS-03 runs, never modify them.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

A = 0.0006098708061170931  # kW^-1, BESS-01, frozen before BESS-03
CAPACITY = 100.0
DT = 0.25
POWERS = (-40, -20, -5, 5, 20, 40)
MAX_ERROR_WH = 20.0  # provisional per-interval accuracy criterion


def validate(root):
    root = Path(root)
    records = []
    for p in POWERS:
        name = f"{'discharge' if p > 0 else 'charge'}_{abs(p)}"
        folder = root / name
        status = json.loads((folder / 'status.json').read_text(encoding='utf-8'))
        metrics = json.loads((folder / 'metrics.json').read_text(encoding='utf-8'))
        if status['state'] != 'approved' or not metrics['approved'] or status['completed_steps'] != 2:
            raise ValueError(f'Incomplete or unapproved run: {name}')
        d = pd.read_csv(folder / 'daily_energy.csv')
        steps = pd.read_csv(folder / 'steps.csv')
        if len(d) != 3 or len(steps) != 2 or not np.allclose(d.time_s, [0, 15, 30], atol=1e-8, rtol=0):
            raise ValueError(f'Unexpected interval grid: {name}')
        if not np.allclose(steps.P_ref_kW, p, atol=1e-8, rtol=0):
            raise ValueError(f'Unexpected reference: {name}')
        a, b = d.iloc[-2], d.iloc[-1]
        actual = CAPACITY * (b.SOC_pu - a.SOC_pu)
        measured = float(b.P_BESS_avg_kW)
        if not np.isfinite([actual, measured, a.SOC_pu, b.SOC_pu]).all():
            raise ValueError(f'Nonfinite measurements: {name}')
        if not (0.201 < min(a.SOC_pu, b.SOC_pu) <= max(a.SOC_pu, b.SOC_pu) < 0.899):
            raise ValueError(f'SOC protection may have intervened: {name}')
        if abs(measured - p) > 0.05:
            raise ValueError(f'Poor power tracking: {name}')
        # Predict from requested power, not realized power.
        pred = -DT * (p + A * p**2)
        pred95 = -DT * (p / .95 if p > 0 else p * .95)
        records.append(dict(experiment=name, reference_kw=p, measured_kw=measured,
                            soc_start=float(a.SOC_pu), soc_end=float(b.SOC_pu),
                            actual_delta_kwh=actual, predicted_delta_kwh=pred,
                            error_quadratic_wh=1000*(pred-actual),
                            error_eta95_wh=1000*(pred95-actual)))
    table = pd.DataFrame(records)
    report = {'coefficient_kw_inverse': A, 'dt_h': DT, 'capacity_kwh': CAPACITY,
              'max_error_tolerance_wh': MAX_ERROR_WH, 'n': len(table)}
    for name, col in [('quadratic','error_quadratic_wh'), ('eta95','error_eta95_wh')]:
        err = table[col].to_numpy()
        report[name] = {'rmse_wh': float(np.sqrt(np.mean(err**2))),
                        'max_abs_error_wh': float(np.max(np.abs(err)))}
    report['approved'] = report['quadratic']['max_abs_error_wh'] <= MAX_ERROR_WH
    # Refuse to overwrite existing validation evidence.
    csv_path, json_path = root / 'validation.csv', root / 'validation_report.json'
    if csv_path.exists() or json_path.exists():
        raise FileExistsError('Validation output already exists; preserve it before rerunning')
    table.to_csv(csv_path, index=False)
    with json_path.open('x', encoding='utf-8') as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(table.to_string(index=False))
    print(json.dumps(report, indent=2))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('results/bess_validation'))
    args = parser.parse_args()
    raise SystemExit(0 if validate(args.root)['approved'] else 1)
