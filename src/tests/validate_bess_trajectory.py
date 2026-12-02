"""Replay existing variable-dispatch PLECS trajectories; no RPC or new simulation."""
import argparse
import csv
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bess_model import BessModel

DEFAULT_RUNS = (
    'results/causal_tests/causal03/original',
    'results/causal_tests/causal03/variant',
    'results/experiments/causal04_charge',
    'results/causal_tests/causal05/run',
)
TOL_WH = 20.0


def load_csv(path):
    with path.open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def replay(run, model):
    run = Path(run)
    report = json.loads((run/'metrics.json').read_text(encoding='utf-8'))
    if not report['approved']:
        raise ValueError(f'Unapproved source experiment: {run}')
    d = load_csv(run/'daily_energy.csv')
    steps = load_csv(run/'steps.csv')
    n = report['metrics']['intervals']
    if n <= 0 or len(d) != n+1 or len(steps) != n:
        raise ValueError(f'Inconsistent trajectory length: {run}')
    if abs(float(d[0]['time_s'])) > 1e-8:
        raise ValueError(f'Expected initial t=0: {run}')
    predicted = float(d[0]['SOC_pu'])
    predicted_ref = predicted
    rows = []
    for k,(before,after,step) in enumerate(zip(d[:-1],d[1:],steps),1):
        t = float(after['time_s'])
        dt = (t-float(before['time_s']))*60/3600
        if not math.isclose(dt, model.dt_h, rel_tol=0, abs_tol=1e-10) or abs(t-float(step['time_s'])) > 1e-8:
            raise ValueError(f'Unexpected time grid: {run}, {k}')
        actual = float(after['SOC_pu'])
        previous = float(before['SOC_pu'])
        p = float(after['P_BESS_avg_kW'])
        ref = float(step['P_ref_kW'])
        if not all(map(math.isfinite, (actual,previous,p,ref))):
            raise ValueError(f'Nonfinite trajectory: {run}')
        measured_net = (float(after['E_discharge_kWh'])-float(before['E_discharge_kWh'])
                        -float(after['E_charge_kWh'])+float(before['E_charge_kWh']))
        if not math.isclose(measured_net,p*dt,rel_tol=0,abs_tol=1e-6):
            raise ValueError(f'Inconsistent AC energy: {run}, {k}')
        # No corrections to predicted states and no clipping: reveal drift.
        one = model.predict_soc(previous,p,dt)
        one_ref = model.predict_soc(previous,ref,dt)
        predicted = model.predict_soc(predicted,p,dt)
        predicted_ref = model.predict_soc(predicted_ref,ref,dt)
        scale = model.capacity_kwh*1000
        rows.append({'run':str(run),'interval':k,'time_s':t,
                     'reference_kw':ref,'measured_kw':p,'actual_soc':actual,
                     'predicted_soc_measured_power':predicted,'predicted_soc_reference':predicted_ref,
                     'one_step_error_wh':(one-actual)*scale,
                     'cumulative_error_wh':(predicted-actual)*scale,
                     'one_step_reference_error_wh':(one_ref-actual)*scale,
                     'cumulative_reference_error_wh':(predicted_ref-actual)*scale})
    def stats(one_key,cum_key):
        e = [r[one_key] for r in rows]
        return {'rmse_one_step_wh': math.sqrt(sum(x*x for x in e)/n),
                'max_one_step_wh':max(map(abs,e)),
                'max_cumulative_wh':max(abs(r[cum_key]) for r in rows),
                'final_error_wh':rows[-1][cum_key]}
    measured = stats('one_step_error_wh','cumulative_error_wh')
    reference = stats('one_step_reference_error_wh','cumulative_reference_error_wh')
    return rows, {'run':str(run),'intervals':n, 'measured_power':measured,
                  'reference_power':reference,
                  'approved':measured['max_one_step_wh']<=TOL_WH}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',nargs='+',type=Path,default=[Path(x) for x in DEFAULT_RUNS])
    p.add_argument('--out',type=Path,default=Path('results/bess_trajectory_validation'))
    args=p.parse_args()
    rows, reports = [], []
    model=BessModel()
    for run in args.runs:
        trajectory, report = replay(run, model)
        rows.extend(trajectory); reports.append(report)
    result={'coefficient_kw_inverse':model.loss_coeff_kw_inv,
            'max_one_step_tolerance_wh':TOL_WH,'runs':reports,
            'approved':all(r['approved'] for r in reports),
            'notes':'Reference-driven and cumulative errors are diagnostic only. No refit. Tests reuse short functional runs, not daily or final holdout validation.'}
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out/'trajectory_comparison.csv').open('x', newline='', encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    (args.out/'trajectory_report.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(result,indent=2,allow_nan=False))
    return 0 if result['approved'] else 1


if __name__=='__main__':
    raise SystemExit(main())
