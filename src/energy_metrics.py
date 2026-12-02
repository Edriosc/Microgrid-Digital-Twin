"""Validate and summarize energy trajectories from PLECS RPC or historical CSV."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

COLS = ['time_s', 'E_import_kWh', 'E_export_kWh', 'E_PV_kWh',
        'E_discharge_kWh', 'E_charge_kWh', 'E_load_kWh', 'P_PCC_avg_kW',
        'P_PV_avg_kW', 'P_BESS_avg_kW', 'P_load_avg_kW', 'P_peak_kW',
        'E_residual_kWh', 'SOC_pu']
TS_SIM = 15.0
DT_H = 0.25


def read_energy(path, raw=False):
    df = pd.read_csv(path, header=None if raw else 'infer')
    if raw:
        if df.shape[1] != len(COLS):
            raise ValueError('Expected 14 columns in historical headerless CSV')
        df.columns = COLS
    missing = set(COLS) - set(df.columns)
    if missing:
        raise ValueError(f'Missing columns: {sorted(missing)}')
    return df[COLS].apply(pd.to_numeric, errors='raise')


def read_steps(steps, initial):
    d = read_energy(steps)
    a = read_energy(initial)
    if len(a) != 1 or a.time_s.iloc[0] != 0:
        raise ValueError('Initial sample must be a single t=0 row')
    return pd.concat([a, d], ignore_index=True)


def evaluate(df, expected_n, threshold_kw=None):
    """Return metrics and independent checks; require the complete expected horizon."""
    if not isinstance(expected_n, int) or expected_n <= 0:
        raise ValueError('expected_n must be a positive integer')
    if threshold_kw is not None and (not np.isfinite(threshold_kw) or threshold_kw < 0):
        raise ValueError('threshold must be finite and nonnegative')
    a = df[COLS].to_numpy(dtype=float)
    if a.shape != (expected_n + 1, len(COLS)) or not np.isfinite(a).all():
        raise ValueError(f'Incomplete or non-finite trajectory: {a.shape}; expected {(expected_n+1, len(COLS))}')
    if not np.allclose(a[:, 0], np.arange(expected_n+1)*TS_SIM, atol=1e-8, rtol=0):
        raise ValueError('Invalid time grid; include t=0 and each completed interval exactly once')
    y = a[:, 1:]
    e = y[:, :6]
    delta = np.diff(e, axis=0)
    d = e[-1] - e[0]
    powers = np.column_stack([delta[:,0]-delta[:,1], delta[:,2], delta[:,3]-delta[:,4], delta[:,5]])/DT_H
    residual = e[:,0]-e[:,1]+e[:,2]+e[:,3]-e[:,4]-e[:,5]
    pcc = y[1:, 6]
    peak = np.r_[0.0, np.maximum.accumulate(np.maximum(pcc, 0))]
    soc = y[:, 12]
    gross = e[:, [0,1,3,4,5]]  # PV is NET energy and may be slightly negative.
    avg_err = float(np.max(np.abs(powers-y[1:,6:10])))
    peak_err = float(np.max(np.abs(peak-y[:,10])))
    formula_err = float(np.max(np.abs(residual-y[:,11])))
    max_res = float(np.max(np.abs(residual)))
    checks = {
        'initial_energy_and_averages_zero': bool(np.max(np.abs(y[0,:12])) <= 1e-6),
        'gross_energy_nonnegative_monotonic': bool(np.min(gross) >= -1e-6 and np.min(np.diff(gross,axis=0)) >= -1e-6),
        'soc_limits_at_samples': bool(np.min(soc) >= 0.2-1e-6 and np.max(soc) <= 0.9+1e-6),
        'average_power': avg_err <= 1e-6,
        'peak': peak_err <= 1e-6,
        'balance_formula': formula_err <= 1e-6,
        'balance_residual': max_res <= 1e-6,
    }
    metrics = {
        'intervals': expected_n, 'duration_h': expected_n*DT_H,
        'E_import_kWh': float(d[0]), 'E_export_kWh': float(d[1]),
        'E_net_import_kWh': float(d[0]-d[1]), 'E_PV_kWh': float(d[2]),
        'E_discharge_kWh': float(d[3]), 'E_charge_kWh': float(d[4]),
        'E_throughput_kWh': float(d[3]+d[4]), 'E_load_kWh': float(d[5]),
        'peak_import_kW': float(peak[-1]), 'peak_interval_end_sim_s': float(a[1+np.argmax(pcc),0]) if peak[-1]>0 else None,
        'SOC_initial_pu': float(soc[0]), 'SOC_final_pu': float(soc[-1]),
        'SOC_min_pu': float(soc.min()), 'SOC_max_pu': float(soc.max()),
        'delta_SOC_pu': float(soc[-1]-soc[0]),
        'max_avg_error_kW': avg_err, 'max_peak_error_kW': peak_err,
        'max_balance_formula_error_kWh': formula_err, 'max_residual_kWh': max_res,
    }
    if threshold_kw is not None:
        exceed = np.maximum(pcc-threshold_kw, 0)
        metrics.update(threshold_kW=float(threshold_kw), exceedance_kWh=float(exceed.sum()*DT_H),
                       exceedance_intervals=int((exceed>0).sum()), exceedance_max_kW=float(exceed.max()))
    return {'approved': all(checks.values()), 'checks': checks, 'metrics': metrics}


def compare(df, baseline, expected_n):
    for x in (df, baseline):
        if len(x) != expected_n+1 or not np.allclose(x.time_s, np.arange(expected_n+1)*TS_SIM, atol=1e-8, rtol=0):
            raise ValueError('Comparison requires the same complete time grid')
        if not np.isfinite(x[COLS].to_numpy(dtype=float)).all():
            raise ValueError('Non-finite comparison input')
    err = np.max(np.abs(df[COLS[1:]].to_numpy()-baseline[COLS[1:]].to_numpy()), axis=0)
    lim = np.array([.01]*6+[.01]*5+[1e-6, 1e-5])
    return pd.DataFrame({'signal': COLS[1:], 'max_abs_error': err, 'limit': lim, 'passed': err <= lim})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument('--energy', type=Path, help='CSV with initial row and energy headers')
    source.add_argument('--steps', type=Path, help='RPC step records, no initial row')
    p.add_argument('--initial', type=Path, help='Required with --steps')
    p.add_argument('--intervals', type=int, required=True, help='Expected number, from manifest')
    p.add_argument('--baseline', type=Path, help='Headerless historical baseline; same profile/policy only')
    p.add_argument('--threshold-kw', type=float)
    p.add_argument('--out', type=Path, required=True, help='New output directory, must not exist')
    args = p.parse_args()
    if args.steps and not args.initial:
        p.error('--initial required with --steps')
    df = read_steps(args.steps, args.initial) if args.steps else read_energy(args.energy)
    report = evaluate(df, args.intervals, args.threshold_kw)
    comp = None
    if args.baseline:
        comp = compare(df, read_energy(args.baseline, raw=True), args.intervals)
        report['checks']['historical_regression'] = bool(comp.passed.all())
        report['approved'] = all(report['checks'].values())
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out/'metrics.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    if comp is not None:
        comp.to_csv(args.out/'comparison.csv', index=False)
    df.to_csv(args.out/'daily_energy.csv', index=False)
    print(json.dumps(report, indent=2))
    if not report['approved']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
