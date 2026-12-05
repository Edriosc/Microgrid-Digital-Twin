"""SUP-02: closed-loop daily energy experiments (2018 development only).

Each policy owns its state. Realized load/PV are plant inputs AFTER the action.
Only the supervisor receives the residual library. No oracle, frozen actions,
DT08/09/10 artifacts, or PLECS are needed. Daily independent SOC resets.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
import time
import traceback

import numpy as np
import pandas as pd
import scipy

from control_contract import ControlDecision, decision_record
from digital_twin import EnergyTwin, TwinState
from forecasting import SIGNALS, STEP, TZ, checked_history
from mpc_control import MPCController, HISTORY, HORIZON, THRESHOLD, WEIGHTS, TS_SIM
from reactive_control import decide as reactive_decide
from supervisor import Supervisor, MAX_SCENARIOS, ACTION_TOL_KW, PEAK_TOL_KW
from twin_rollout import REACTIVE
from twin_screening import dates_for_day, load_inputs

ROOT = Path(__file__).resolve().parents[1]
POLICIES = ('baseline', 'reactive', 'mpc', 'supervisor')
SOC0 = .60
PILOT_DAYS = ('2018-01-01', '2018-01-04', '2018-02-01', '2018-11-06',
              '2018-11-28', '2018-12-05')
VERSION = 'SUP02-v1'
# Exact inputs audited in SUP-01B; refuse accidental replacement/recalibration.
FROZEN_PROVENANCE = dict(
    clean_sha256='a9465fd525275e45d7b209d62de31e45c5846a7e5228ca9b34d9a623b6be2d77',
    forecast_report_sha256='feb34705b4f2270e4c1fe1320c7249c8e99370565671d91a7d2395000231c1ae',
    library_sha256='68b7e49a060aeabcbb1f7ccf6b5cae11df66e043dd1b680e51b64c0492a2a859',
    report_sha256='5815b0c0ac05c3e89cfdafa1e83c114a7f950ee7b87a410f42b93742f379d5a7',
    input_sha256='a9465fd525275e45d7b209d62de31e45c5846a7e5228ca9b34d9a623b6be2d77')
SOURCES = ('supervisor_experiments.py', 'supervisor.py', 'twin_screening.py',
           'digital_twin.py', 'bess_model.py', 'control_contract.py',
           'mpc_control.py', 'mpc.py', 'reactive_control.py', 'twin_rollout.py',
           'twin_uncertainty.py', 'twin_multiscenario.py', 'forecasting.py',
           'forecast_adaptive.py', 'forecast_evaluation.py',
           'forecast_adaptive_evaluation.py', 'forecast_residuals.py',
           'forecast_uncertainty.py')
SCENARIO_COLUMNS = ('local_date', 'policy', 'boundary', 'scenario_index', 'branch',
                    'first_reference_kw', 'pair_mpc_solves', 'pair_elapsed_s',
                    'issue_utc', 'donor_index', 'seed', 'donor_issue_utc',
                    'donor_window_end_utc', 'pool_size', 'pool_level', 'peak_kw')
SUP_REASONS = ('initial_zero', 'equal_references', 'fallback_mpc_no_completed_donors',
               'expected_peak_mpc', 'expected_peak_tie_mpc', 'expected_peak_reactive')
FILES = ('steps.jsonl', 'scenarios.jsonl', 'steps.csv', 'scenarios.csv', 'metrics.json')


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    raise TypeError(f'Cannot serialize {type(value).__name__}')


def write_json(path, obj):
    path = Path(path)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False, default=json_default),
                    encoding='utf-8')
    temp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def append_jsonl(handle, row):
    handle.write(json.dumps(row, allow_nan=False, default=json_default) + '\n')


def write_csv(path, frame):
    path = Path(path)
    temp = path.with_name(path.name + '.tmp')
    frame.to_csv(temp, index=False)
    temp.replace(path)


def day_inputs(archive, day):
    """Select one complete local day, preserve UTC DST grid and past-only history."""
    start, idx = dates_for_day(day)
    hist_idx = pd.date_range(start-HISTORY*STEP, periods=HISTORY, freq=STEP)
    history = checked_history(archive.reindex(hist_idx)[list(SIGNALS)])
    actual = archive.reindex(idx)[list(SIGNALS)].copy()
    values = actual.to_numpy(float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError(f'Incomplete or invalid realized profile: {day}')
    return start, history, actual


def simulate_episode(day, history, actual, forecaster, library, policy, *, on_step=None):
    """Return (interval records, branch records, daily metrics).

    The actual frame belongs to this plant loop only. Validating its grid and
    completeness before starting is data QA, not input to any controller.
    Each successful action uses the previous completed interval observation.
    on_step receives only completed records for durable incremental output.
    """
    if policy not in POLICIES:
        raise ValueError(f'Unknown policy: {policy}')
    start, idx = dates_for_day(day)
    day = start.tz_convert(TZ).date().isoformat()
    if not actual.index.equals(idx):
        raise ValueError('Actual must cover the complete UTC-grid local day')
    values = actual[list(SIGNALS)].to_numpy(float, copy=True)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError('Invalid realized powers')
    values.setflags(write=False)
    controller = MPCController(start, history, forecaster) if policy in ('mpc', 'supervisor') else None
    if controller is not None and controller.k != 0:
        raise RuntimeError('Expected a fresh controller')
    supervisor = Supervisor(controller, library) if policy == 'supervisor' else None
    twin = EnergyTwin()
    if controller is not None and controller.bess != twin.model:
        raise ValueError('MPC and plant BESS mismatch')
    if twin.model != REACTIVE.quadratic_model():
        raise ValueError('Reactive and plant BESS mismatch')
    state, obs = TwinState(SOC0, 0.), None
    transitions, steps, scenarios = [], [], []
    t0 = time.perf_counter()
    for k, issue in enumerate(idx):
        try:
            if controller is not None and controller.k != k:
                raise RuntimeError('Live MPC counter mismatch before decision')
            td = time.perf_counter()
            audit, branches = {}, []
            if policy == 'baseline':
                action = ControlDecision(0., 'initial_zero_no_observation' if k == 0 else 'baseline')
            elif policy == 'reactive':
                action = reactive_decide(obs, REACTIVE)
            elif policy == 'mpc':
                action, audit = controller.decide(obs)
            else:
                result = supervisor.decide(obs)
                action, audit = result.decision, result.decision_record()
                branches = [dict(local_date=day, policy=policy, **row)
                            for row in result.scenario_records()]
                if audit['sup_boundary'] != k or len(branches) != 2*audit['sup_effective_s']:
                    raise RuntimeError('Supervisor decision / branch count mismatch')
                if k and (audit['sup_soc_pu'] != state.soc_pu or audit['sup_peak_hist_kw'] != state.peak_kw):
                    raise RuntimeError('Supervisor not synchronized to its own plant')
                candidate = result.mpc_candidate if result.selected == 'mpc' else result.reactive_candidate
                if action.p_ref_kw != candidate.p_ref_kw:
                    raise RuntimeError('Applied reference differs from selected candidate')
            elapsed = time.perf_counter()-td
            if controller is not None and controller.k != k+1:
                raise RuntimeError('Live MPC did not advance exactly once')
            if k == 0 and action.p_ref_kw != 0.:
                raise RuntimeError('First reference must be zero')
            before = state
            # Realization happens only here, after the decision is committed.
            tr = twin.step(before, action.p_ref_kw, *values[k])
            state = tr.after
            row = dict(local_date=day, policy=policy, boundary=k,
                       issue_utc=issue.isoformat(), stop_utc=(issue+STEP).isoformat(),
                       time_s=k*TS_SIM, stop_s=(k+1)*TS_SIM,
                       load_kw=tr.load_kw, pv_kw=tr.pv_kw, net_kw=tr.net_kw,
                       p_ref_kw=tr.requested_kw, bess_kw=tr.bess_kw, pcc_kw=tr.pcc_kw,
                       soc_before=before.soc_pu, soc_after=state.soc_pu,
                       peak_before_kw=before.peak_kw, peak_after_kw=state.peak_kw,
                       loss_kw=tr.loss_kw, grid_charge_kw=tr.grid_charge_kw,
                       stored_delta_kwh=tr.stored_delta_kwh,
                       reference_correction_kw=tr.reference_correction_kw,
                       decision_elapsed_s=elapsed, **decision_record(obs, action), **audit)
            transitions.append(tr)
            steps.append(row)
            scenarios.extend(branches)
            if on_step is not None:
                on_step(row, branches)
            obs = tr.observation((k+1)*TS_SIM, (issue+STEP).to_pydatetime())
        except Exception as exc:
            raise RuntimeError(f'{day} {policy} boundary={k} issue={issue.isoformat()}: {exc}') from exc
    metrics = twin.metrics(transitions)
    if metrics['intervals'] != len(idx) or (controller is not None and controller.k != len(idx)):
        raise RuntimeError('Incomplete episode')
    if (metrics['soc_min_pu'] < twin.model.soc_min-1e-9 or
            metrics['soc_max_pu'] > twin.model.soc_max+1e-9):
        raise RuntimeError('SOC operational bounds violated')
    frame = pd.DataFrame(steps)
    sf = pd.DataFrame(scenarios) if scenarios else pd.DataFrame(columns=SCENARIO_COLUMNS)
    metrics.update(local_date=day, policy=policy,
                   decision_time_sum_s=float(frame.decision_elapsed_s.sum()),
                   decision_time_max_s=float(frame.decision_elapsed_s.max()),
                   decision_time_p95_s=float(frame.decision_elapsed_s.quantile(.95)),
                   elapsed_s=time.perf_counter()-t0,
                   real_mpc_solves=len(idx)-1 if controller is not None else 0,
                   virtual_mpc_solves=0, total_mpc_solves=0,
                   selected_mpc_count=None, selected_reactive_count=None,
                   initial_zero_count=None, equal_references_count=None,
                   fallback_count=None, evaluated_count=None, scenario_count=None,
                   mean_scenarios_per_evaluated_decision=None,
                   reactive_fraction_among_evaluated=None)
    if policy == 'supervisor':
        reasons = frame.sup_reason.value_counts()
        if not set(reasons.index).issubset(SUP_REASONS):
            raise RuntimeError('Unexpected supervisor reason')
        selected = frame.sup_selected.value_counts()
        evaluated = int((frame.sup_effective_s > 0).sum())
        count = int(frame.sup_effective_s.sum())
        if (len(sf) != 2*count or int(reasons.get('initial_zero', 0)) != 1
                or int(selected.get('mpc', 0)+selected.get('reactive', 0)) != len(idx)
                or int(frame.sup_real_mpc_solves.sum()) != len(idx)-1
                or evaluated + sum(int(reasons.get(r, 0)) for r in SUP_REASONS[:3]) != len(idx)
                or not np.array_equal(frame.sup_virtual_mpc_solves.to_numpy(),
                                      2*frame.sup_effective_s.to_numpy()*np.maximum(0, frame.mpc_horizon.to_numpy()-1))):
            raise RuntimeError('Supervisor accounting mismatch')
        if count:
            # pair counts/time are repeated on MM and RM; never sum both.
            if sf.duplicated(['boundary','scenario_index','branch']).any() or not sf.groupby(['boundary','scenario_index']).size().eq(2).all():
                raise RuntimeError('Invalid branch identities')
            if set(sf.branch) != {'MM','RM'} or (pd.to_datetime(sf.donor_window_end_utc,utc=True) > start).any():
                raise RuntimeError('Invalid branch labels or future donor')
            if int(sf.loc[sf.branch=='MM','pair_mpc_solves'].sum()) != int(frame.sup_virtual_mpc_solves.sum()):
                raise RuntimeError('Branch and decision solve counts disagree')
        metrics.update(virtual_mpc_solves=int(frame.sup_virtual_mpc_solves.sum()),
            selected_mpc_count=int(selected.get('mpc', 0)),
            selected_reactive_count=int(selected.get('reactive', 0)),
            initial_zero_count=int(reasons.get('initial_zero', 0)),
            equal_references_count=int(reasons.get('equal_references', 0)),
            fallback_count=int(reasons.get('fallback_mpc_no_completed_donors', 0)),
            evaluated_count=evaluated, scenario_count=count,
            mean_scenarios_per_evaluated_decision=count/evaluated if evaluated else None,
            reactive_fraction_among_evaluated=int(selected.get('reactive',0))/evaluated if evaluated else None)
    metrics['total_mpc_solves'] = metrics['real_mpc_solves']+metrics['virtual_mpc_solves']
    return frame, sf, metrics


def execute_policy(dest, day, history, actual, forecaster, library, policy, *, resume):
    """Completed policy-days are immutable. Partial attempts are archived, not resumed mid-day."""
    dest = Path(dest)
    marker = dest/'complete.json'
    if marker.exists():
        if not resume:
            raise FileExistsError(dest)
        info = read_json(marker)
        if (info['local_date'] != day or info['policy'] != policy
                or info['intervals'] != len(actual) or set(info['sha256']) != set(FILES)):
            raise ValueError(f'Checkpoint identity mismatch: {dest}')
        for name, digest in info['sha256'].items():
            if sha(dest/name) != digest:
                raise ValueError(f'Corrupt checkpoint: {dest/name}')
        metrics = read_json(dest/'metrics.json')
        if (metrics['local_date'], metrics['policy'], metrics['intervals']) != (day, policy, len(actual)):
            raise ValueError('Checkpoint metrics mismatch')
        return metrics
    if dest.exists():
        if not resume:
            raise FileExistsError(dest)
        n = 1
        while dest.with_name(dest.name+f'.incomplete_{n:03d}').exists():
            n += 1
        dest.rename(dest.with_name(dest.name+f'.incomplete_{n:03d}'))
    dest.mkdir(parents=True, exist_ok=False)
    status = dict(local_date=day, policy=policy, completed_intervals=0, status='running')
    write_json(dest/'status.json', status)
    try:
        with (dest/'steps.jsonl').open('w', encoding='utf-8') as f, (dest/'scenarios.jsonl').open('w', encoding='utf-8') as g:
            def persist(row, branches):
                append_jsonl(f, row)
                for b in branches:
                    append_jsonl(g, b)
                f.flush(); g.flush()
                status['completed_intervals'] = row['boundary']+1
                write_json(dest/'status.json', status)
                if policy == 'supervisor' and (status['completed_intervals'] % 12 == 0 or status['completed_intervals'] == len(actual)):
                    print(f'  {day} supervisor: {status["completed_intervals"]}/{len(actual)} intervals', flush=True)
            steps, scenarios, metrics = simulate_episode(day, history, actual, forecaster, library, policy, on_step=persist)
        write_csv(dest/'steps.csv', steps)
        write_csv(dest/'scenarios.csv', scenarios)
        write_json(dest/'metrics.json', metrics)
        status['status'] = 'approved'
        write_json(dest/'status.json', status)
        write_json(marker, dict(local_date=day, policy=policy, intervals=len(actual),
                                sha256={name:sha(dest/name) for name in FILES}))
        return metrics
    except BaseException as exc:
        status.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
                      error=repr(exc), traceback=traceback.format_exc())
        write_json(dest/'status.json', status)
        raise


def aggregate(metrics):
    daily = pd.DataFrame(metrics)
    if daily.duplicated(['local_date','policy']).any() or not daily.groupby('local_date').policy.agg(set).map(lambda s: s == set(POLICIES)).all():
        raise ValueError('Expected one completed result per policy and day')
    if not daily.groupby('local_date').intervals.nunique().eq(1).all():
        raise ValueError('Different day lengths across policies')
    daily = daily.sort_values(['local_date','policy']).reset_index(drop=True)
    fields = ('peak_kw','exceedance_kwh','throughput_kwh','import_kwh','export_kwh','grid_charge_kwh','loss_kwh','soc_final_pu')
    comparison = daily.pivot(index='local_date', columns='policy', values=list(fields))
    comparison.columns = [f'{policy}_{field}' for field,policy in comparison.columns]
    comparison = comparison.reset_index()
    for ref in ('baseline','reactive','mpc'):
        for field in fields:
            comparison[f'sup_minus_{ref}_{field}'] = comparison[f'supervisor_{field}']-comparison[f'{ref}_{field}']
    for ref in ('reactive','mpc','supervisor'):
        comparison[f'{ref}_peak_reduction_vs_baseline_kw'] = comparison.baseline_peak_kw-comparison[f'{ref}_peak_kw']
    summary = []
    for policy in POLICIES:
        g = daily[daily.policy == policy]
        d = g.merge(daily[daily.policy=='mpc'][['local_date','peak_kw']].rename(columns={'peak_kw':'mpc_peak_kw'}), on='local_date',validate='one_to_one')
        delta = d.peak_kw-d.mpc_peak_kw
        row = dict(policy=policy, days=len(g), intervals=int(g.intervals.sum()),
            peak_mean_kw=float(g.peak_kw.mean()), peak_p95_kw=float(g.peak_kw.quantile(.95)),
            peak_max_kw=float(g.peak_kw.max()),
            mean_peak_delta_vs_mpc_kw=float(delta.mean()),
            days_better_than_mpc=int((delta < -PEAK_TOL_KW).sum()),
            days_tied_with_mpc=int((delta.abs() <= PEAK_TOL_KW).sum()),
            days_worse_than_mpc=int((delta > PEAK_TOL_KW).sum()),
            **{f'mean_{f}':float(g[f].mean()) for f in fields if f != 'peak_kw'},
            real_mpc_solves=int(g.real_mpc_solves.sum()), virtual_mpc_solves=int(g.virtual_mpc_solves.sum()),
            total_mpc_solves=int(g.total_mpc_solves.sum()),
            decision_time_sum_s=float(g.decision_time_sum_s.sum()),
            decision_time_max_s=float(g.decision_time_max_s.max()))
        if policy=='supervisor':
            for name in ('selected_mpc_count','selected_reactive_count','initial_zero_count','equal_references_count','fallback_count','evaluated_count','scenario_count'):
                row[name] = int(g[name].sum())
            n=row['evaluated_count']
            row['reactive_fraction_among_evaluated']=row['selected_reactive_count']/n if n else None
        summary.append(row)
    return daily, comparison, pd.DataFrame(summary)


def run_campaign(archive, forecaster, library, dates, out, *, provenance, resume=False):
    dates = tuple(dates)
    if not dates or len(dates) != len(set(dates)):
        raise ValueError('Dates must be nonempty and unique')
    for day in dates:
        start, _ = dates_for_day(day)
        if day != start.tz_convert(TZ).date().isoformat():
            raise ValueError('Use canonical YYYY-MM-DD dates')
    config = dict(version=VERSION, dates=list(dates), policies=list(POLICIES),
        initial_soc_pu=SOC0, initial_peak_kw=0., threshold_kw=THRESHOLD,
        bess_model=asdict(EnergyTwin().model), mpc_weights=asdict(WEIGHTS),
        max_horizon=HORIZON, max_scenarios=MAX_SCENARIOS,
        action_tolerance_kw=ACTION_TOL_KW, peak_tolerance_kw=PEAK_TOL_KW,
        data_provenance=provenance,
        source_sha256={name:sha(Path(__file__).with_name(name)) for name in SOURCES},
        environment=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__),
        notes=['2018 development only; independent local-day resets at SOC .60; no terminal SOC equality.',
               'Realized powers applied only after action. All four policies have independent state.',
               'SUP02 pilot dates selected for functional diagnosis; not representative annual evidence.',
               'Incomplete policy-day restarts from midnight on resume; completed policy-days verified by SHA256.',
               'Paired scenario timing/count is duplicated by branch; sum only MM rows.',
               'Negative peak delta supervisor-minus-reference is beneficial; energy and SOC are separate KPIs.'])
    out = Path(out)
    if out.exists():
        if not resume or read_json(out/'config.json') != config:
            raise ValueError('Output exists / resume configuration mismatch')
    else:
        out.mkdir(parents=True, exist_ok=False)
        write_json(out/'config.json', config)
    results = []
    t0 = time.perf_counter()
    for n,day in enumerate(dates,1):
        _,history,actual = day_inputs(archive,day)
        for policy in POLICIES:
            dest = out/'days'/day/policy
            metrics = execute_policy(dest,day,history,actual,forecaster,library,policy,resume=resume)
            results.append(metrics)
            print(f'{n}/{len(dates)} {day} {policy}: peak={metrics["peak_kw"]:.6f} kW, SOC={metrics["soc_final_pu"]:.6f}, decision={metrics["decision_time_sum_s"]:.2f}s', flush=True)
        # Refresh aggregates only after all four policies of this day finish.
        daily,comparison,summary = aggregate(results)
        for name,frame in (('daily_metrics',daily),('comparisons',comparison),('summary',summary)):
            write_csv(out/(name+'.csv'),frame)
        write_json(out/'progress.json',dict(completed_days=n,requested_days=len(dates),complete=n==len(dates)))
    print(summary.to_string(index=False),flush=True)
    print(f'Output: {out}; this invocation wall time: {time.perf_counter()-t0:.2f}s',flush=True)
    return daily, comparison, summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--pilot',action='store_true',help='Six predefined functional dates')
    g.add_argument('--date',action='append',help='Repeat for selected YYYY-MM-DD dates in 2018')
    g.add_argument('--all-days',action='store_true',help='All 365 development days; run pilot first')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--clean',type=Path,default=ROOT/'results/eda/clean_15min.csv')
    p.add_argument('--forecast-report',type=Path,default=ROOT/'results/forecast/adaptive_validation/forecast_report.json')
    p.add_argument('--residual-report',type=Path,default=ROOT/'results/forecast/residuals/residual_report.json')
    p.add_argument('--library',type=Path,default=ROOT/'results/forecast/residuals/residual_library.npz')
    a=p.parse_args()
    dates=PILOT_DAYS if a.pilot else tuple(pd.date_range('2018-01-01','2018-12-31').strftime('%Y-%m-%d')) if a.all_days else tuple(a.date)
    archive,forecaster,library,provenance=load_inputs(a.clean,a.forecast_report,a.residual_report,a.library,False)
    if provenance != FROZEN_PROVENANCE:
        raise ValueError('Frozen SUP-01B input provenance mismatch; inspect hashes, do not silently recalibrate')
    run_campaign(archive,forecaster,library,dates,a.out,provenance=provenance,resume=a.resume)


if __name__=='__main__':
    main()
