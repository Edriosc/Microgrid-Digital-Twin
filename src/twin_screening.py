"""DT-08A: annual offline diagnostic of fixed-first-action peak oracles.

Only 2018 development. Two causal source trajectories (MPC/reactive), daily
SOC reset as in MPC-02c. Realized future is used ONLY after both actions are
fixed, for retrospective oracle/error metrics. One common chronological virtual
scenario per issue/seed, not per source policy. No supervisor or 2019 scoring.
"""
from pathlib import Path
from dataclasses import asdict
import argparse
import json
import time
import numpy as np
import pandas as pd

from forecasting import STEP, TZ, SIGNALS, checked_history
from forecast_evaluation import ROOT, VALIDATION_START, VALIDATION_END, load_development, sha
from forecast_residuals import restore_model, SOURCES
from forecast_uncertainty import ResidualLibrary
from mpc_control import MPCController, HORIZON, HISTORY, TS_SIM, THRESHOLD, WEIGHTS
from twin_uncertainty import nominal_at_boundary
from twin_rollout import REACTIVE
from reactive_control import decide
from digital_twin import EnergyTwin, TwinState
from twin_oracle import solve_oracle, MODES, AUDIT_TOL

POLICIES = ('mpc', 'reactive')
ACTION_TOL = 1e-9  # Numerical equality only, not practical indifference.
SOC0 = .6
PILOT = tuple(f'2018-{m:02d}-15' for m in range(1,13))


def dates_for_day(day):
    start = pd.Timestamp(day,tz=TZ).tz_convert('UTC')
    if start != start.tz_convert(TZ).normalize().tz_convert('UTC'):
        raise ValueError('Expected local midnight')
    end = (start.tz_convert(TZ)+pd.DateOffset(days=1)).tz_convert('UTC')
    if not VALIDATION_START <= start < end <= VALIDATION_END:
        raise ValueError('Only 2018 development dates permitted')
    return start, pd.date_range(start,end,freq=STEP,inclusive='left')


def oracle_fields(twin,state,frame,m,r,mode):
    a=solve_oracle(twin,state,frame,m,mode=mode)
    b=solve_oracle(twin,state,frame,r,mode=mode)
    lo,hi=a.lower_kw-b.upper_kw,a.upper_kw-b.lower_kw
    pref='mpc' if hi < -AUDIT_TOL else 'reactive' if lo > AUDIT_TOL else 'unresolved_or_tie'
    d=a.peak_kw-b.peak_kw
    return dict(mpc_kw=a.peak_kw,reactive_kw=b.peak_kw,delta_kw=d,
                delta_lower_kw=lo,delta_upper_kw=hi,preference=pref,
                conservative_preference='mpc' if m<r else 'reactive',
                conservative_regret_kw=max(0., -d if m>r else d),
                mpc_bisections=a.iterations,reactive_bisections=b.iterations)


def error_fields(nominal,actual):
    x=nominal.net_kw.to_numpy(float)
    y=(actual.load_kw-actual.pv_kw).to_numpy(float)
    e=x-y
    j=int(np.argmax(y)); jhat=int(np.argmax(x))
    mask=y>=THRESHOLD
    return dict(net_mae_kw=float(np.mean(abs(e))),net_rmse_kw=float(np.sqrt(np.mean(e*e))),
        net_bias_kw=float(np.mean(e)),first_error_kw=float(e[0]),
        peak_forecast_kw=float(x[jhat]),peak_actual_kw=float(y[j]),
        peak_error_kw=float(x[jhat]-y[j]),error_at_actual_peak_kw=float(e[j]),
        peak_time_error_min=15*(jhat-j),critical_mae_kw=float(np.mean(abs(e[mask]))) if mask.any() else None)


def screen_day(archive, forecaster, day, *, library=None, seeds=(42,), modes=MODES):
    """Both source policies use the same observed exogenous prefix. Each has
    its own SOC, historical peak, controller and observation. No future data
    enter candidate computation. Returns one row per source/issue and a long
    oracle table per distinct-action source/issue/trajectory/mode.
    """
    start,idx=dates_for_day(day)
    history=archive.reindex(pd.date_range(start-HISTORY*STEP,periods=HISTORY,freq=STEP))[list(SIGNALS)]
    actual=archive.reindex(idx)[list(SIGNALS)]
    if not np.isfinite(actual.to_numpy(float)).all() or (actual.to_numpy(float)<0).any():
        raise ValueError(f'Incomplete or invalid day {day}')
    if not modes or any(m not in MODES for m in modes) or len(set(modes))!=len(modes):
        raise ValueError('Invalid oracle modes')
    if any(isinstance(s,bool) or not isinstance(s,int) or s<0 for s in seeds) or len(set(seeds))!=len(seeds):
        raise ValueError('Invalid seeds')
    twin=EnergyTwin()
    controllers={p:MPCController(start,history,forecaster) for p in POLICIES}
    state={p:TwinState(SOC0,0.) for p in POLICIES}
    obs={p:None for p in POLICIES}
    rows=[]; oracles=[]
    eligible=int((library.eligible & (library.issues+96*STEP<=start)).sum()) if library is not None else 0
    for k,issue in enumerate(idx):
        nominal=nominal_at_boundary(controllers['mpc'],obs['mpc'])
        candidates={}
        for p in POLICIES:
            m,audit=controllers[p].decide(obs[p]); r=decide(obs[p],REACTIVE)
            if k:
                if audit['mpc_horizon']!=len(nominal) or not np.isclose(audit['mpc_forecast_net_kw'],nominal.net_kw.iloc[0],rtol=0,atol=1e-9):
                    raise RuntimeError('Nominal predictor divergence')
            candidates[p]=(m.p_ref_kw,r.p_ref_kw)
        # Only now can future realized powers enter retrospective diagnostics.
        h=len(nominal)
        future=actual.iloc[k:k+h]
        if not future.index.equals(nominal.index): raise RuntimeError('Horizon mismatch')
        errors=error_fields(nominal,future)
        distinct=any(abs(m-r)>ACTION_TOL for m,r in candidates.values())
        scenarios=[]
        if distinct and eligible:
            for seed in seeds:
                v=library.generate_development(nominal,seed=seed,episode_start=start)
                if pd.Timestamp(v.metadata['donor_window_end_utc'])>start: raise RuntimeError('Future donor')
                scenarios.append(('virtual',seed,v.frame,v.metadata))
        for p in POLICIES:
            m,r=candidates[p]; s=state[p]; o=obs[p]
            same=abs(m-r)<=ACTION_TOL
            u=m if p=='mpc' else r
            transition=twin.step(s,u,*actual.iloc[k].to_numpy(float))
            key=dict(local_date=str(day),boundary=k,issue_utc=issue.isoformat(),
                     local_hour=issue.tz_convert(TZ).hour,source_policy=p)
            base=dict(**key,horizon=h,remaining_day_intervals=len(idx)-k,
                      soc_pu=s.soc_pu,peak_hist_kw=s.peak_kw,
                      observed_net_kw=None if o is None else o.net_kw,
                      first_mpc_kw=m,first_reactive_kw=r,action_delta_kw=m-r,
                      same_action=same,eligible_donors=eligible,
                      virtual_status='disabled' if library is None else 'no_pre_day_donors' if not eligible else 'same_action' if same else 'evaluated',
                      forecast_fallback_points=int(nominal.used_profile_fallback.sum()),
                      actual_load_kw=transition.load_kw,actual_pv_kw=transition.pv_kw,
                      applied_kw=transition.bess_kw,pcc_kw=transition.pcc_kw,
                      soc_after=transition.after.soc_pu,peak_after_kw=transition.after.peak_kw,
                      **errors)
            rows.append(base)
            if not same:
                for kind,seed,frame,meta in [('realized',None,future,{}),*scenarios]:
                    for mode in modes:
                        fields=oracle_fields(twin,s,frame,m,r,mode)
                        oracles.append(dict(**key,trajectory=kind,scenario_seed=seed,mode=mode,
                            donor_issue_utc=meta.get('donor_issue_utc'),donor_window_end_utc=meta.get('donor_window_end_utc'),
                            pool_size=meta.get('pool_size'),pool_level=meta.get('pool_level'),
                            virtual_peak_kw=float((frame.load_kw-frame.pv_kw).max()),
                            **fields))
            state[p]=transition.after
            obs[p]=transition.observation((k+1)*TS_SIM,(issue+STEP).to_pydatetime())
    return pd.DataFrame(rows),pd.DataFrame(oracles)


ORACLE_COLUMNS=['local_date','boundary','issue_utc','local_hour','source_policy','trajectory','scenario_seed','mode',
    'donor_issue_utc','donor_window_end_utc','pool_size','pool_level','virtual_peak_kw','mpc_kw','reactive_kw','delta_kw',
    'delta_lower_kw','delta_upper_kw','preference','conservative_preference','conservative_regret_kw','mpc_bisections','reactive_bisections']


def summarize(boundaries,oracles):
    """Counts by source and scenario type; NOT iid confidence intervals."""
    coverage=boundaries.groupby('source_policy').agg(days=('local_date','nunique'),boundaries=('boundary','size'),
        equal_actions=('same_action','sum'),no_donor_boundaries=('virtual_status',lambda s:int((s=='no_pre_day_donors').sum()))).reset_index()
    coverage['distinct_actions']=coverage.boundaries-coverage.equal_actions
    groups=[]
    for key,g in oracles.groupby(['source_policy','trajectory','mode'],sort=True):
        resolved=g.preference.isin(POLICIES)
        groups.append(dict(zip(['source_policy','trajectory','mode'],key),days=g.local_date.nunique(),
            evaluations=len(g),unique_boundaries=g[['local_date','boundary']].drop_duplicates().shape[0],
            prefers_mpc=int((g.preference=='mpc').sum()),prefers_reactive=int((g.preference=='reactive').sum()),
            unresolved_or_tie=int((~resolved).sum()),
            conservative_matches=int((resolved & (g.preference==g.conservative_preference)).sum()),
            conservative_disagrees=int((resolved & (g.preference!=g.conservative_preference)).sum()),
            mean_delta_kw=g.delta_kw.mean(),mean_conservative_regret_kw=g.conservative_regret_kw.mean(),
            p95_conservative_regret_kw=g.conservative_regret_kw.quantile(.95),max_conservative_regret_kw=g.conservative_regret_kw.max()))
    daily=boundaries.groupby(['local_date','source_policy']).agg(intervals=('boundary','size'),peak_kw=('peak_after_kw','max'),
        final_soc_pu=('soc_after','last'),equal_actions=('same_action','sum')).reset_index()
    return coverage,pd.DataFrame(groups),daily


def load_inputs(clean,forecast_report,residual_report,library_path,actual_only):
    report=json.loads(Path(forecast_report).read_text(encoding='utf-8'))
    digest=sha(clean); fd=sha(forecast_report)
    if report['input_sha256']!=digest or set(report['source_sha256'])!=set(SOURCES):
        raise ValueError('FORECAST-02 provenance mismatch')
    for name,h in report['source_sha256'].items():
        if sha(Path(__file__).with_name(name))!=h: raise ValueError(f'Forecast source mismatch: {name}')
    if report['lambdas']['daily_adaptive']!={'load_kw':.97,'pv_kw':.91}: raise ValueError('Unexpected forecast parameters')
    archive=load_development(clean); forecaster=restore_model(archive,report)
    library=None; provenance=dict(clean_sha256=digest,forecast_report_sha256=fd)
    if not actual_only:
        residual=json.loads(Path(residual_report).read_text(encoding='utf-8'))
        if residual['input_sha256']!=digest or residual['forecast02_report_sha256']!=fd:
            raise ValueError('Residual provenance mismatch')
        library=ResidualLibrary.load(library_path,residual_report)
        provenance.update(library.provenance)
    return archive,forecaster,library,provenance


def run(archive,forecaster,library,dates,out,*,seeds=(42,),modes=MODES,provenance=None,resume=False):
    out=Path(out); dates=tuple(dates)
    if not dates or len(set(dates))!=len(dates): raise ValueError('Expected distinct dates')
    for d in dates: dates_for_day(d)
    config=dict(version='DT08A-v1',dates=list(dates),scenario_seeds=list(seeds),modes=list(modes),
        actual_only=library is None,source_policies=list(POLICIES),initial_soc=SOC0,threshold_kw=THRESHOLD,
        mpc_weights=asdict(WEIGHTS),horizon_max=HORIZON,action_tolerance_kw=ACTION_TOL,
        data_provenance=provenance or {},source_sha256={name:sha(Path(__file__).with_name(name)) for name in
        ('twin_screening.py','twin_oracle.py','digital_twin.py','bess_model.py','mpc_control.py','mpc.py','reactive_control.py','twin_rollout.py','twin_uncertainty.py','forecast_uncertainty.py',*SOURCES,'forecast_residuals.py')},
        notes=['2018 development only; daily SOC reset; realized future used only for offline oracle and error diagnostics.',
               'One shared chronological virtual trajectory per issue/seed; no donor fallback to future.',
               'No oracle solve for identical actions; excluded from preference denominators.',
               'Horizon capped at 96 on fall DST day; actual and virtual diagnostics use identical target grid.',
               'Counts are dependent; no iid inference or claim of final policy performance.'])
    if out.exists():
        if not resume: raise FileExistsError(out)
        if json.loads((out/'config.json').read_text(encoding='utf-8'))!=config: raise ValueError('Resume configuration mismatch')
    else:
        out.mkdir(parents=True); (out/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    parts=out/'days';parts.mkdir(exist_ok=True)
    for i,day in enumerate(dates):
        dest=parts/day
        if (dest/'complete.json').exists():
            if not resume: raise FileExistsError(dest)
            print(f'{i+1}/{len(dates)} {day}: already complete',flush=True);continue
        t=time.perf_counter(); b,o=screen_day(archive,forecaster,day,library=library,seeds=seeds,modes=modes)
        dest.mkdir(exist_ok=True)
        b.to_csv(dest/'boundaries.csv',index=False);o.reindex(columns=ORACLE_COLUMNS).to_csv(dest/'oracles.csv',index=False)
        temp=dest/'complete.tmp';temp.write_text(json.dumps(dict(boundaries=len(b),oracles=len(o),elapsed_s=time.perf_counter()-t)),encoding='utf-8');temp.replace(dest/'complete.json')
        print(f'{i+1}/{len(dates)} {day}: {len(b)} boundaries, {len(o)} oracle pairs, {time.perf_counter()-t:.1f}s',flush=True)
    b=pd.concat([pd.read_csv(parts/d/'boundaries.csv') for d in dates],ignore_index=True)
    os=[pd.read_csv(parts/d/'oracles.csv') for d in dates];o=pd.concat([x for x in os if len(x)],ignore_index=True) if any(len(x) for x in os) else pd.DataFrame(columns=ORACLE_COLUMNS)
    coverage,summary,daily=summarize(b,o)
    for name,frame in [('boundaries',b),('oracles',o),('coverage',coverage),('summary',summary),('daily_source_metrics',daily)]:
        frame.to_csv(out/(name+'.csv'),index=False)
    print(coverage.to_string(index=False));print(summary.to_string(index=False));print(f'Outputs: {out}')
    return b,o,coverage,summary,daily


def main():
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True);g.add_argument('--all-days',action='store_true');g.add_argument('--pilot',action='store_true');g.add_argument('--date',action='append')
    p.add_argument('--out',type=Path,required=True);p.add_argument('--resume',action='store_true')
    p.add_argument('--actual-only',action='store_true');p.add_argument('--seed',type=int,action='append');p.add_argument('--mode',choices=MODES,action='append')
    p.add_argument('--clean',type=Path,default=ROOT/'results/eda/clean_15min.csv')
    p.add_argument('--forecast-report',type=Path,default=ROOT/'results/forecast/adaptive_validation/forecast_report.json')
    p.add_argument('--residual-report',type=Path,default=ROOT/'results/forecast/residuals/residual_report.json')
    p.add_argument('--library',type=Path,default=ROOT/'results/forecast/residuals/residual_library.npz')
    a=p.parse_args()
    dates=tuple(pd.date_range('2018-01-01','2018-12-31').strftime('%Y-%m-%d')) if a.all_days else PILOT if a.pilot else tuple(a.date)
    archive,f,lib,prov=load_inputs(a.clean,a.forecast_report,a.residual_report,a.library,a.actual_only)
    run(archive,f,lib,dates,a.out,seeds=tuple(a.seed or [42]),modes=tuple(a.mode or MODES),provenance=prov,resume=a.resume)

if __name__=='__main__': main()
