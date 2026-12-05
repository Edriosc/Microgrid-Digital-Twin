"""CAUSAL-02: manual RPC integration test, run from repository root.

Reuses CAUSAL-01 as reference and simulates two steps of an isolated,
synthetic perturbation. Never modifies the original case or canonical model.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments import check_case, copy_case, run_experiment, write_json
from plecs_profiles import LOAD_FILE, PV_FILE, sha256
from energy_metrics import COLS


def prepare_variant(source, target):
    m, t = check_case(source)
    if m['split'] != 'validation' or len(t) < 2:
        raise ValueError('Expected a validation case with at least two intervals')
    copy_case(source, target)
    # Perturb ONLY the second interval [15,30) s. The first is unchanged.
    for filename, col, increment in ((LOAD_FILE, 'load_kw', 10.0),
                                     (PV_FILE, 'pv_kw', 5.0)):
        p = pd.read_csv(target / filename)
        p.loc[1, 'P_ref_W'] += increment * 1000
        p.to_csv(target / filename, index=False, float_format='%.12g')
        t.loc[1, col] += increment
    t['net_kw'] = t.load_kw - t.pv_kw
    t.to_csv(target / 'timeline.csv', index=False, float_format='%.12g')
    net = t.net_kw.to_numpy()
    dt = m['dt_h']
    m['ideal_zero_dispatch'] = {
        'load_kwh': float(t.load_kw.sum()*dt),
        'pv_kwh': float(t.pv_kw.sum()*dt),
        'import_kwh': float(np.maximum(net, 0).sum()*dt),
        'export_kwh': float(np.maximum(-net, 0).sum()*dt),
        'peak_kw': float(max(0, net.max())),
    }
    m['input_sha256'] = {f: sha256(target/f) for f in m['input_sha256']}
    m['notes'] = list(m.get('notes', [])) + [
        'SYNTHETIC CAUSAL-02 TEST: not an authentic historical trajectory.',
        'Second interval only: +10 kW load, +5 kW PV. Original load_kvar retained; unused by plant.',
        'clean_sha256 identifies the unmodified source dataset, not the synthetic variant.',
    ]
    m['synthetic_test'] = {'source_manifest_sha256': sha256(source/'manifest.json'),
                           'start_sim_s': 15.0, 'stop_sim_s': 30.0,
                           'load_delta_kw': 10.0, 'pv_delta_kw': 5.0}
    write_json(target/'manifest.json', m)
    check_case(target)


def compare_boundary(base, variant):
    required = ['time_s', 'P_ref_kW', 'P_load_avg_kW', 'P_PV_avg_kW',
                'P_PCC_avg_kW', 'P_BESS_avg_kW', 'SOC_pu', 'P_PCC_meas_W',
                'P_PV_meas_W', 'P_load_meas_W', 'P_BESS_W']
    for d in (base, variant):
        if len(d) < 2 or not np.array_equal(d.time_s.iloc[:2], [15., 30.]):
            raise ValueError('Expected the first two completed intervals at 15 and 30 s')
        if not np.isfinite(d[required].iloc[:2].to_numpy(dtype=float)).all():
            raise ValueError('Nonfinite observations')
        if not (d.P_ref_kW.iloc[:2] == 0).all():
            raise ValueError('Both experiments must use zero dispatch')
    # Existing engineering regression limits for energy channels; a provisional
    # 1 W discrimination tolerance for the new instantaneous measurements.
    limits = dict(zip(COLS[1:], [.01]*6+[.01]*5+[1e-6, 1e-5]))
    limits.update({c: 1.0 for c in required if c.endswith('_W')})
    data = []
    for col, tol in limits.items():
        a, b = float(base[col].iloc[0]), float(variant[col].iloc[0])
        data.append({'signal': col, 'reference_t15': a, 'variant_t15': b,
                     'abs_difference': abs(b-a), 'tolerance': tol,
                     'passed': abs(b-a) <= tol})
    comparison = pd.DataFrame(data)
    d30 = {c: float(variant[c].iloc[1]-base[c].iloc[1]) for c in
           ('P_load_avg_kW','P_PV_avg_kW','P_PCC_avg_kW','P_BESS_avg_kW')}
    # These are deliberately broad discrimination bounds for this perturbation,
    # not new controller tracking specifications or general model tolerances.
    checks = {'same_boundary_observation_t15': bool(comparison.passed.all()),
              'load_perturbation_visible_t30': 9.5 <= d30['P_load_avg_kW'] <= 10.5,
              'pv_perturbation_visible_t30': 4.5 <= d30['P_PV_avg_kW'] <= 5.5,
              'net_perturbation_visible_t30': 4.0 <= d30['P_PCC_avg_kW'] <= 6.0}
    return comparison, {'checks': checks, 'delta_t30_kW': d30,
                        'approved': all(checks.values())}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference', type=Path, default=Path('results/experiments/causal01'))
    p.add_argument('--out', type=Path, default=Path('results/causal_tests/causal02'))
    a = p.parse_args()
    ref, out = a.reference.resolve(), a.out.resolve()
    status = json.loads((ref/'status.json').read_text(encoding='utf-8'))
    config = json.loads((ref/'experiment.json').read_text(encoding='utf-8'))
    if status['state'] != 'approved' or status['completed_steps'] < 2 or config['p_ref_kw'] != 0:
        raise ValueError('Reference must be an approved zero-dispatch run')
    source = ref/'plant'
    m, _ = check_case(source)
    if m['local_date'] != '2018-01-15':
        raise ValueError('This test is designed for CAUSAL-01, 2018-01-15')
    base = pd.read_csv(ref/'steps.csv')
    for c in ('P_PCC_meas_W','P_PV_meas_W','P_load_meas_W','P_BESS_W'):
        if c not in base:
            raise ValueError(f'Reference missing new RPC channel: {c}')
    out.mkdir(parents=True, exist_ok=False)
    variant = out/'case'
    prepare_variant(source, variant)
    report_rpc = run_experiment(out/'run', case=variant, steps=2, p_ref_kw=0.0,
                                url=config.get('rpc_url','http://localhost:1080'),
                                timeout=config['solver']['Timeout'])
    comp, report = compare_boundary(base, pd.read_csv(out/'run'/'steps.csv'))
    report['checks']['energy_validation'] = bool(report_rpc['approved'])
    report['approved'] = all(report['checks'].values())
    report['reference_steps_sha256'] = sha256(ref/'steps.csv')
    comp.to_csv(out/'boundary_comparison.csv', index=False)
    write_json(out/'causality_report.json', report)
    print(json.dumps(report, indent=2))
    return 0 if report['approved'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
