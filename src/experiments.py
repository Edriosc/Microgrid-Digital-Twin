"""Sequential PLECS experiment runner. Run from the repository root.

Close any open Micro-grid models before starting. The runner loads an isolated
copy and never automatically closes a model after an unsuccessful RPC call.
"""
import argparse
from contextlib import nullcontext
# SUP03-v1 supervisor integration
import csv
import json
import math
import re
import shutil
import subprocess
import traceback
import xmlrpc.client
from datetime import datetime, timezone
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from plecs_profiles import (ROOT, LOAD_FILE, PV_FILE, BESS_FILE, make_case, sha256)
from plecs_interface import (PlecsInterface, NoRetryTransport, TS_SIM, ALPHA, DT_H, P_MAX_KW)
from energy_metrics import COLS, read_energy, read_steps, evaluate, compare
from control_contract import ControlObservation, decision_record
from reactive_control import ReactiveConfig, decide

MODEL = 'Micro-grid'
FILES = (LOAD_FILE, PV_FILE, BESS_FILE, 'timeline.csv')


def write_json(path, payload):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def git_info():
    def git(*args):
        try:
            return subprocess.check_output(['git', *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    return {'commit': git('rev-parse', 'HEAD'), 'branch': git('branch', '--show-current'),
            'tracked_changes': git('status', '--porcelain', '--untracked-files=no'),
            'module_sha256': {p: sha256(Path(__file__).with_name(p)) for p in
                ('experiments.py', 'plecs_interface.py', 'plecs_profiles.py', 'energy_metrics.py',
                 'control_contract.py', 'reactive_control.py', 'bess_model.py')}}


def check_case(case, allow_test=False):
    """Verify manifest, hashes and input grid before making any RPC call."""
    case = Path(case)
    m = json.loads((case/'manifest.json').read_text(encoding='utf-8'))
    if m['split'] not in ('train', 'validation', 'test'):
        raise ValueError('Unknown dataset split')
    year = int(m['local_date'][:4])
    split = 'train' if 2015 <= year <= 2017 else 'validation' if year == 2018 else 'test' if year == 2019 else None
    if split != m['split']:
        raise ValueError('Date/split mismatch')
    if split == 'test' and not allow_test:
        raise ValueError('2019 reserved: explicit --allow-test required')
    n = m['intervals']
    if type(n) is not int or n not in (92, 96, 100):
        raise ValueError('Invalid daily interval count')
    for key, val in {'ts_sim_s': TS_SIM, 'alpha': ALPHA, 'dt_h': DT_H,
                     'duration_sim_s': n*TS_SIM, 'duration_energy_h': n*DT_H}.items():
        if m[key] != val:
            raise ValueError(f'Incompatible manifest: {key}')
    if m['model'] != MODEL + '.plecs' or sha256(case/m['model']) != m['model_sha256']:
        raise ValueError('Model file/hash mismatch')
    header = (case/m['model']).read_text(encoding='utf-8-sig')[:512]
    if not re.search(r'^\s*Name\s+"Micro-grid"\s*$', header, re.M):
        raise ValueError('Unexpected internal model name')
    if set(m['input_sha256']) != set(FILES):
        raise ValueError('Unexpected manifest input files')
    for name in FILES:
        if sha256(case/name) != m['input_sha256'][name]:
            raise ValueError(f'Input hash mismatch: {name}')
    t = pd.read_csv(case/'timeline.csv')
    if len(t) != n or not np.array_equal(t.start_sim_s, np.arange(n)*TS_SIM) or not np.array_equal(t.stop_sim_s, np.arange(1,n+1)*TS_SIM):
        raise ValueError('Invalid timeline grid')
    stamp = pd.to_datetime(t.timestamp_utc, utc=True, errors='raise')
    first = pd.Timestamp(m['start_utc'])
    last = pd.Timestamp(m['end_utc'])
    expected = pd.date_range(first, periods=n, freq='15min')
    if not pd.DatetimeIndex(stamp).equals(expected) or expected[-1]+pd.Timedelta(minutes=15) != last:
        raise ValueError('Invalid UTC timeline')
    # Also check numerical agreement between exported inputs and timeline.
    for name, col in ((LOAD_FILE, 'load_kw'), (PV_FILE, 'pv_kw'), (BESS_FILE, None)):
        p = pd.read_csv(case/name)
        cols = ['time_s', 'P_ref_W'] + ([] if name == LOAD_FILE else ['Q_ref_var'])
        if list(p.columns) != cols or len(p) != n+1 or not np.isfinite(p.to_numpy(dtype=float)).all():
            raise ValueError(f'Invalid profile: {name}')
        if not np.array_equal(p.time_s, np.arange(n+1)*TS_SIM):
            raise ValueError(f'Invalid profile grid: {name}')
        vals = t[col].to_numpy(dtype=float)*1000 if col else np.zeros(n)
        if np.any(vals < 0) or not np.allclose(p.P_ref_W, np.r_[vals, vals[-1]], atol=1e-6, rtol=1e-11):
            raise ValueError(f'Power/timeline mismatch: {name}')
        if name != LOAD_FILE and not np.all(p.Q_ref_var == 0):
            raise ValueError(f'Expected zero Q: {name}')
    return m, t


def copy_case(source, target):
    target.mkdir(exist_ok=False)
    for name in (MODEL+'.plecs', 'manifest.json', *FILES):
        shutil.copy2(source/name, target/name)


def run_experiment(out, *, case=None, day=None, clean=None, model=None, steps=None,
                   p_ref_kw=0.0, threshold_kw=None, reference_energy=None,
                   allow_test=False, url='http://localhost:1080', timeout=120.0,
                   plant_factory=PlecsInterface, proxy_factory=xmlrpc.client.ServerProxy,
                   reactive=None, mpc=False, forecast_report=None,
                   supervisor=False, residual_report=None, library_path=None):
    """Run fixed, reactive, nominal MPC or supervisor policy; controllers never receive the real timeline.

    Factories are injectable for tests without PLECS. A successful run closes
    only the copy it loaded; failures preserve all records and do not retry.
    """
    if (case is None) == (day is None):
        raise ValueError('Specify exactly one of case or day')
    p_ref_kw, timeout = float(p_ref_kw), float(timeout)
    if not math.isfinite(p_ref_kw) or abs(p_ref_kw) > P_MAX_KW:
        raise ValueError('Reference outside BESS limits')
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('Invalid timeout')
    if mpc and supervisor:
        raise ValueError("Choose MPC or supervisor, not both")
    if not supervisor and (residual_report is not None or library_path is not None):
        raise ValueError("Residual inputs require supervisor policy")
    if mpc or supervisor:
        from mpc_control import THRESHOLD
        if reactive is not None or p_ref_kw != 0:
            raise ValueError("MPC is incompatible with another dispatch policy")
        if threshold_kw is not None and threshold_kw != THRESHOLD:
            raise ValueError("MPC threshold is frozen at 80 kW")
        threshold_kw = THRESHOLD
    elif forecast_report is not None:
        raise ValueError("forecast_report requires MPC or supervisor policy")
    if reactive is not None:
        if not isinstance(reactive, ReactiveConfig):
            raise TypeError('Expected ReactiveConfig')
        if p_ref_kw != 0:
            raise ValueError('Constant reference is incompatible with reactive control')
        if (reactive.capacity_kwh, reactive.power_kw, reactive.soc_min, reactive.soc_max, reactive.dt_h) != (100., P_MAX_KW, .2, .9, DT_H):
            raise ValueError('Reactive limits must match the canonical plant')
        if threshold_kw is not None and threshold_kw != reactive.threshold_kw:
            raise ValueError('Metric and control thresholds differ')
        threshold_kw = reactive.threshold_kw
    if threshold_kw is not None and (not math.isfinite(threshold_kw) or threshold_kw < 0):
        raise ValueError('Invalid metric threshold')
    if steps is not None and (type(steps) is not int or steps <= 0):
        raise ValueError('steps must be a positive integer')
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    status = {'state': 'preparing', 'completed_steps': 0, 'model_loaded': False,
              'started_utc': datetime.now(timezone.utc).isoformat()}
    write_json(out/'status.json', status)
    tic = perf_counter()
    proxy = None
    try:
        if day is not None:
            source, _ = make_case(clean or ROOT/'results/eda/clean_15min.csv',
                                  model or ROOT/'plecs/Micro-grid.plecs', day,
                                  out/'generated', allow_test)
        else:
            source = Path(case).resolve()
        m, _ = check_case(source, allow_test)
        n = m['intervals'] if steps is None else steps
        if n > m['intervals']:
            raise ValueError('Requested horizon exceeds case duration')
        reference = None
        if reference_energy is not None:
            reference = read_energy(reference_energy)
            # Validate horizon/grid and energy consistency before starting RPC.
            if not evaluate(reference, n)['approved']:
                raise ValueError('Reference energy trajectory failed validation')
            shutil.copy2(reference_energy, out/'reference_energy.csv')
        plant_dir = out/'plant'
        copy_case(source, plant_dir)
        m, timeline = check_case(plant_dir, allow_test)
        controller, mpc_meta = None, None
        supervisor_controller, supervisor_meta, journal = None, None, None
        if mpc or supervisor:
            from mpc_control import load_controller
            if m["split"] != "validation":
                raise ValueError("MPC-03 permits only 2018")
            controller, mpc_meta = load_controller(
                m["start_utc"], clean or ROOT/"results/eda/clean_15min.csv",
                forecast_report or ROOT/"results/forecast/adaptive_validation/forecast_report.json",
                m["clean_sha256"])
            controller.history.to_csv(out/"mpc_initial_history.csv", index_label="timestamp_utc")
            mpc_meta["initial_history_sha256"] = sha256(out/"mpc_initial_history.csv")
            if supervisor:
                from supervisor_plecs import load_supervisor, SupervisorJournal
                supervisor_controller, supervisor_meta = load_supervisor(
                    controller, mpc_meta,
                    residual_report or ROOT/'results/forecast/residuals/residual_report.json',
                    library_path or ROOT/'results/forecast/residuals/residual_library.npz')
                journal = SupervisorJournal(out)
        config = {'source_case': str(source.resolve()), 'model_path': str(plant_dir/(MODEL+'.plecs')),
                  'date': m['local_date'], 'split': m['split'], 'steps': n,
                  'case_intervals': m['intervals'], 'duration_sim_s': n*TS_SIM,
                  'duration_energy_h': n*DT_H, 'policy': 'supervisor' if supervisor else 'mpc' if mpc else ('reactive' if reactive is not None else ('zero' if p_ref_kw == 0 else 'constant')),
                  'reactive_config': asdict(reactive) if reactive is not None else None,
                  'bess_model': asdict(reactive.quadratic_model()) if reactive is not None and reactive.energy_model == 'quadratic' else None,
                  'p_ref_kw': None if (mpc or supervisor or reactive is not None) else p_ref_kw, 'q_ref_var': 0, 'threshold_kw': threshold_kw,
                  'reference_energy': str(Path(reference_energy).resolve()) if reference_energy is not None else None,
                  'reference_sha256': sha256(out/'reference_energy.csv') if reference is not None else None,
                  'solver': {'Solver':'radau','AbsTol':1e-4,'RelTol':1e-5,'MaxStep':0.02,'Timeout':timeout},
                  'rpc_url': url, 'git': git_info()}
        if mpc or supervisor:
            config['mpc_config'] = mpc_meta
            config['bess_model'] = mpc_meta['bess_model']
        if supervisor:
            config['supervisor_config'] = supervisor_meta
        write_json(out/'experiment.json', config)
        proxy = proxy_factory(url, transport=NoRetryTransport())
        # A successful get means a model of that name is already open. Never
        # close it on the user's behalf. A missing model may return an RPC Fault.
        try:
            proxy.plecs.get(MODEL)
        except xmlrpc.client.Fault:
            pass
        else:
            raise RuntimeError('Micro-grid already open; close it manually before retrying')
        status['state'] = 'loading'
        write_json(out/'status.json', status)
        proxy.plecs.load(str((plant_dir/(MODEL+'.plecs')).resolve()))
        status.update(state='running', model_loaded=True)
        write_json(out/'status.json', status)
        print(f"CASE {m['local_date']} | {n}/{m['intervals']} steps | policy={config['policy']}", flush=True)
        timings = []
        with plant_factory(url=url, model=MODEL, timeout=timeout) as plant, (out/'steps.csv').open('x', newline='', encoding='utf-8') as f, (journal if journal is not None else nullcontext()):
            plant.reset()
            writer = None
            observation = None
            start_utc = datetime.fromisoformat(m['start_utc'])
            for k in range(n):
                # The policy sees only the last completed boundary, not timeline.
                mpc_audit = {}
                if supervisor_controller is not None:
                    if controller.k != k:
                        raise RuntimeError('Supervisor controller counter mismatch before decision')
                    result = supervisor_controller.decide(observation)
                    if controller.k != k+1:
                        raise RuntimeError('Supervisor controller counter mismatch after decision')
                    decision = result.decision
                    mpc_audit = journal.record(k, observation, result)
                elif controller is not None:
                    decision, mpc_audit = controller.decide(observation)
                else:
                    decision = decide(observation, reactive) if reactive is not None else None
                action = decision.p_ref_kw if decision is not None else p_ref_kw
                if not math.isfinite(action) or abs(action) > P_MAX_KW:
                    raise ValueError('Policy returned an invalid reference')
                step = plant.step(action)
                if k == 0:
                    pd.DataFrame([{'time_s':step.start_s, **step.initial}])[COLS].to_csv(out/'initial_sample.csv', index=False)
                row = step.as_record()
                if decision is not None:
                    row.update(decision_record(observation, decision))
                row.update(mpc_audit)
                # Profile comparison is post-action diagnostics only.
                row['P_load_ideal_kW'] = float(timeline.iloc[k].load_kw)
                row['P_PV_ideal_kW'] = float(timeline.iloc[k].pv_kw)
                row['load_error_kW'] = row['P_load_avg_kW'] - row['P_load_ideal_kW']
                row['pv_error_kW'] = row['P_PV_avg_kW'] - row['P_PV_ideal_kW']
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(row)); writer.writeheader()
                writer.writerow(row); f.flush()
                timings.append(step.runtime_rpc_s)
                status['completed_steps'] = k+1
                write_json(out/'status.json', status)
                if reactive is not None or controller is not None:
                    observation = ControlObservation.from_sample(step.stop_s, step.final, start_utc, ALPHA)
                print(f"{k+1}/{n} | t={step.stop_s:.0f}s | P_ref={action:+.3f} kW | PCC={row['P_PCC_avg_kW']:.3f} kW | SOC={row['SOC_pu']:.9f} | RPC={step.runtime_rpc_s:.2f}s", flush=True)
        df = read_steps(out/'steps.csv', out/'initial_sample.csv')
        report = evaluate(df, n, threshold_kw)
        if reference is not None:
            comp = compare(df, reference, n)
            comp.to_csv(out/'comparison.csv', index=False)
            report['checks']['reference_regression'] = bool(comp.passed.all())
            report['approved'] = all(report['checks'].values())
        rows = pd.read_csv(out/'steps.csv')
        report['diagnostics'] = {'max_load_error_kW': float(rows.load_error_kW.abs().max()),
                                 'max_pv_error_kW': float(rows.pv_error_kW.abs().max()),
                                 'rpc_total_s': float(sum(timings)), 'rpc_mean_s': float(np.mean(timings)),
                                 'rpc_max_s': float(max(timings))}
        if journal is not None:
            report['supervisor'] = journal.summarize(rows)
            report['checks']['supervisor_rpc_alignment'] = True
            report['approved'] = all(report['checks'].values())
        df.to_csv(out/'daily_energy.csv', index=False)
        write_json(out/'metrics.json', report)
        # Only close on complete RPC execution. Never close on timeout/failure.
        proxy.plecs.close(MODEL)
        status.update(state='approved' if report['approved'] else 'validation_failed', model_loaded=False)
        print(json.dumps(report, indent=2), flush=True)
        return report
    except BaseException as exc:
        status.update(state='failed', error_type=type(exc).__name__, error=str(exc))
        (out/'error.txt').write_text(traceback.format_exc(), encoding='utf-8')
        raise
    finally:
        status['wall_total_s'] = perf_counter()-tic
        status['finished_utc'] = datetime.now(timezone.utc).isoformat()
        write_json(out/'status.json', status)
        if proxy is not None:
            proxy('close')()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--case', type=Path, help='Existing generated profile directory')
    g.add_argument('--date', help='Generate an isolated case for local date YYYY-MM-DD')
    p.add_argument('--clean', type=Path)
    p.add_argument('--model', type=Path)
    p.add_argument('--steps', type=int, help='Prefix of case, default complete local day')
    p.add_argument('--p-ref-kw', type=float, default=0.0, help='Constant active reference, default zero')
    p.add_argument('--policy', choices=('fixed','reactive','mpc','supervisor'), default='fixed')
    p.add_argument('--forecast-report', type=Path, help='FORECAST-02 report for frozen MPC policy')
    p.add_argument('--residual-report', type=Path, help='Frozen FORECAST-03 report for supervisor')
    p.add_argument('--library', type=Path, help='Frozen FORECAST-03 residual library for supervisor')
    p.add_argument('--threshold-kw', type=float, help='Metric threshold; also control threshold for reactive')
    p.add_argument('--charge-mode', choices=('pv_only','grid_headroom'))
    p.add_argument('--energy-model', choices=('constant_efficiency','quadratic'),
                   help='Reactive energy model; defaults to quadratic unless efficiencies are supplied')
    p.add_argument('--eta-charge', type=float)
    p.add_argument('--eta-discharge', type=float)
    p.add_argument('--reference-energy', type=Path, help='Headered trajectory, same profile/policy/horizon only')
    p.add_argument('--out', type=Path, required=True, help='New directory, never overwritten')
    p.add_argument('--allow-test', action='store_true')
    p.add_argument('--url', default='http://localhost:1080')
    p.add_argument('--timeout', type=float, default=120.0)
    a = p.parse_args()
    if a.case and (a.clean or a.model):
        p.error('--clean/--model only valid with --date')
    reactive = None
    if a.policy == 'reactive':
        if a.threshold_kw is None or a.charge_mode is None:
            p.error('reactive requires threshold and charge mode')
        mode = a.energy_model or ('constant_efficiency' if a.eta_charge is not None or a.eta_discharge is not None else 'quadratic')
        try:
            reactive = ReactiveConfig(a.threshold_kw, a.charge_mode, a.eta_charge,
                                      a.eta_discharge, energy_model=mode)
        except ValueError as exc:
            p.error(str(exc))
    elif any(x is not None for x in (a.charge_mode, a.eta_charge, a.eta_discharge, a.energy_model)):
        p.error('charge mode, energy model and efficiencies require reactive policy')
    if a.forecast_report is not None and a.policy not in ('mpc','supervisor'):
        p.error('--forecast-report requires --policy mpc or supervisor')
    if a.policy != 'supervisor' and (a.residual_report is not None or a.library is not None):
        p.error('--residual-report/--library require --policy supervisor')
    report = run_experiment(a.out, case=a.case, day=a.date, clean=a.clean, model=a.model,
                            steps=a.steps, p_ref_kw=a.p_ref_kw, threshold_kw=a.threshold_kw,
                            reference_energy=a.reference_energy, allow_test=a.allow_test,
                            url=a.url, timeout=a.timeout, reactive=reactive,
                            mpc=a.policy == 'mpc', forecast_report=a.forecast_report,
                            supervisor=a.policy == 'supervisor', residual_report=a.residual_report,
                            library_path=a.library)
    return 0 if report['approved'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
