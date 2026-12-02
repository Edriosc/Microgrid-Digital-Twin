"""MPC-02c: daily causal energy-only screening on 2018, never 2019.

Pilot dates and grid fixed before simulation. No uncertainty library, PLECS,
terminal restoration or automatic selection. Initial action zero for all policies.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict
from itertools import product
from pathlib import Path
import json
import time
import numpy as np
import pandas as pd
from bess_model import BessModel
from control_contract import ControlObservation
from reactive_control import ReactiveConfig, decide
from forecast_evaluation import ROOT, VALIDATION_START, VALIDATION_END, load_development, sha
from forecasting import STEP, TZ, SIGNALS
from forecast_residuals import restore_model
from mpc import MPCWeights, solve_mpc, horizon_until_midnight

SOC0 = .6
TH = 80.
PILOT_DAYS = tuple(sorted({f'2018-{m:02d}-15' for m in range(1,13)} | {
    '2018-02-01','2018-12-05','2018-03-11','2018-11-04'}))
TRACE_DAYS = {'2018-02-01','2018-12-05'}
GRID = tuple(product((24,48,96),(0.,1.,10.),(.1,1.,10.)))
REACTIVE = ReactiveConfig(TH,'pv_only',None,None,energy_model='quadratic')


def get_day(archive, day):
    start = pd.Timestamp(day,tz=TZ).tz_convert('UTC')
    end = (start.tz_convert(TZ)+pd.DateOffset(days=1)).tz_convert('UTC')
    if not VALIDATION_START <= start < end <= VALIDATION_END:
        raise ValueError('Only 2018 local dates permitted')
    idx = pd.date_range(start,end,freq=STEP,inclusive='left')
    actual = archive.reindex(idx)[list(SIGNALS)].to_numpy(float)
    if not np.isfinite(actual).all() or (actual<0).any():
        raise ValueError(f'Incomplete or invalid day {day}')
    return idx, actual


def prepare_day(archive, day, forecast_model, max_horizon=96):
    """Cache common causal forecasts, independent of control configuration.

    The archive is read only through strict past-only slices for the predictor.
    Complete observed pre-day history is allowed even though SOC resets daily.
    Current actuals are separately stored for plant transitions only.
    """
    idx,actual = get_day(archive,day)
    plans = [None]; fallbacks = [None]
    for issue in idx[1:]:
        h = horizon_until_midnight(issue,max_horizon)
        hist = archive.loc[issue-97*STEP:issue-STEP,list(SIGNALS)]
        f = forecast_model.forecast('daily_adaptive',issue,hist,horizon=h)
        expected = pd.date_range(issue,periods=h,freq=STEP)
        if not f.index.equals(expected):
            raise ValueError('Forecast target mismatch')
        d = f['net_kw'].to_numpy(float,copy=True)
        if not np.isfinite(d).all(): raise ValueError('Invalid nominal forecast')
        d.setflags(write=False)
        plans.append(d)
        fallbacks.append(f['used_profile_fallback'].to_numpy(bool,copy=True))
    return idx, actual, plans, fallbacks


def config_name(candidate):
    h,q,r = candidate
    return f'mpc_H{h}_qe{q:g}_r{r:g}'


def simulate_day(prepared, policy, candidate=None, model=None):
    """Returns interval records, no forecast future actual input to solve_mpc."""
    idx,actual,plans,fallbacks = prepared
    b = BessModel() if model is None else model
    if policy not in ('baseline','reactive','mpc'):
        raise ValueError('Unknown policy')
    if policy=='mpc':
        h,q,r = candidate
        if h not in (24,48,96): raise ValueError('Invalid candidate horizon')
        weights = MPCWeights(q,r)
    soc,peak,obs = SOC0,0.,None
    rows=[]
    for k,issue in enumerate(idx):
        # Do not access actual[k] until action fixed. First action matches CTRL-02/03.
        result=None; H=0; fb=0; reason='initial_zero_no_observation' if k==0 else 'baseline'
        p=0.
        if k and policy=='reactive':
            action=decide(obs,REACTIVE); p=action.p_ref_kw; reason=action.reason
        elif k and policy=='mpc':
            H=horizon_until_midnight(issue,h)
            if plans[k] is None or len(plans[k])<H: raise ValueError('Missing cached forecast')
            d=plans[k][:H]; fb=int(fallbacks[k][:H].sum())
            try:
                result=solve_mpc(d,soc,peak,weights,model=b,threshold_kw=TH)
            except Exception as exc:
                raise RuntimeError(f'{config_name(candidate)} at {issue}: SOC={soc:.12g}, peak={peak:.12g}: {exc}') from exc
            p=result.p_ref_kw; reason='mpc'
        limited=b.limit_reference(p,soc)
        correction=abs(limited-p)
        if correction>1e-5: raise RuntimeError('First action outside BESS limits')
        p=limited
        load,pv=map(float,actual[k]); net=load-pv; pcc=net-p
        before=soc; soc=b.predict_soc(soc,p)
        if not b.soc_min-1e-9<=soc<=b.soc_max+1e-9:
            raise RuntimeError(f'SOC violation at {issue}: {soc}')
        loss=b.loss_kw(p); peak_before=peak; peak=max(peak,pcc,0.)
        rows.append(dict(issue_utc=issue.isoformat(),step=k,load_kw=load,pv_kw=pv,net_kw=net,
            bess_kw=p,pcc_kw=pcc,soc_before=before,soc_after=soc,peak_before_kw=peak_before,peak_after_kw=peak,
            loss_kw=loss,grid_charge_kw=max(0.,max(-p,0.)-max(-net,0.)),reason=reason,
            horizon=H,forecast_fallback_points=fb,nominal_first_net_kw=np.nan if result is None else float(plans[k][0]),
            planned_peak_kw=np.nan if result is None else result.peak_kw,
            planned_final_soc=np.nan if result is None else float(result.soc_pu[-1]),
            solver_runtime_s=0. if result is None else result.runtime_s,
            solver_iterations=0 if result is None else result.iterations,
            solver_lp_rounds=0 if result is None else result.lp_rounds,
            solver_recovery="none" if result is None else result.solver_recovery,
            solver_path="not_applicable" if result is None else result.solver_path,
            initial_solver_status=None if result is None else result.initial_solver_status,
            recovery_gap=0. if result is None or result.recovery_gap is None else result.recovery_gap,
            solver_violation=0. if result is None else result.max_constraint_violation,
            power_roundoff_kw=correction))
        obs=ControlObservation((k+1)*15,(issue+STEP).to_pydatetime(),soc,load,pv,pcc,p,pcc,load,pv,p,peak)
    return pd.DataFrame(rows)


def day_metrics(x, b=None):
    b=BessModel() if b is None else b
    dt=b.dt_h; p=x.bess_kw; pcc=x.pcc_kw
    baseline=max(0.,float(x.net_kw.max())); peak=max(0.,float(pcc.max()))
    terminal=b.capacity_kwh*(float(x.soc_after.iloc[-1])-SOC0)
    if abs(terminal+dt*(p+x.loss_kw).sum())>1e-7: raise RuntimeError('Energy balance failed')
    return dict(intervals=len(x),baseline_peak_kw=baseline,peak_kw=peak,peak_reduction_kw=baseline-peak,
        import_kwh=float(dt*pcc.clip(lower=0).sum()),export_kwh=float(dt*(-pcc).clip(lower=0).sum()),
        exceedance_kwh=float(dt*(pcc-TH).clip(lower=0).sum()),throughput_kwh=float(dt*p.abs().sum()),
        grid_charge_kwh=float(dt*x.grid_charge_kw.sum()),loss_kwh=float(dt*x.loss_kw.sum()),
        soc_final_pu=float(x.soc_after.iloc[-1]),terminal_delta_kwh=terminal,
        terminal_deficit_kwh=max(0.,-terminal),terminal_surplus_kwh=max(0.,terminal),
        soc_min_pu=float(min(x.soc_before.min(),x.soc_after.min())),
        soc_max_pu=float(max(x.soc_before.max(),x.soc_after.max())),
        solves=int((x.reason=='mpc').sum()),solver_runtime_s=float(x.solver_runtime_s.sum()),
        max_solver_runtime_s=float(x.solver_runtime_s.max()),max_solver_violation=float(x.solver_violation.max()),
        max_power_roundoff_kw=float(x.power_roundoff_kw.max()),forecast_fallback_points=int(x.forecast_fallback_points.sum()),
        solver_recoveries=int((x.solver_recovery!="none").sum()),
        status8_certified=int((x.solver_recovery=="status8_certified").sum()),
        other_status_certified=int((x.solver_recovery=="other_status_certified").sum()),
        analytic_zero=int((x.solver_path=="analytic_zero").sum()),
        initial_status4=int((x.initial_solver_status==4).sum()),
        initial_status9=int((x.initial_solver_status==9).sum()),
        equivalent_peak_certified=int((x.solver_recovery=="equivalent_peak_certified").sum()),
        lp_outer_certified=int((x.solver_recovery=="lp_outer_certified").sum()),
        lp_rounds=int(x.solver_lp_rounds.sum()),
        max_recovery_gap=float(x.recovery_gap.max()))


def summarize(daily):
    reactive=daily[daily.configuration=='pv_only_80'].set_index('local_date').peak_kw
    rows=[]
    for name,g in daily.groupby('configuration',sort=False):
        delta=g.set_index('local_date').peak_kw-reactive
        reduction=g.peak_reduction_kw
        rows.append(dict(configuration=name,days=len(g),intervals=int(g.intervals.sum()),
            configured_horizon=g.configured_horizon.iloc[0],q_excess=g.q_excess.iloc[0],r_effort=g.r_effort.iloc[0],
            daily_peak_p95_kw=float(g.peak_kw.quantile(.95)),daily_peak_mean_kw=float(g.peak_kw.mean()),
            max_peak_kw=float(g.peak_kw.max()),mean_peak_reduction_kw=float(reduction.mean()),
            days_peak_worsened=int((reduction<-1e-8).sum()),days_better_than_reactive=int((delta<-1e-8).sum()),
            days_equal_reactive=int((delta.abs()<=1e-8).sum()),days_worse_than_reactive=int((delta>1e-8).sum()),
            mean_exceedance_kwh=float(g.exceedance_kwh.mean()),mean_throughput_kwh=float(g.throughput_kwh.mean()),
            mean_loss_kwh=float(g.loss_kwh.mean()),mean_grid_charge_kwh=float(g.grid_charge_kwh.mean()),
            mean_import_kwh=float(g.import_kwh.mean()),mean_export_kwh=float(g.export_kwh.mean()),
            mean_terminal_deficit_kwh=float(g.terminal_deficit_kwh.mean()),
            mean_abs_terminal_delta_kwh=float(g.terminal_delta_kwh.abs().mean()),
            mean_terminal_soc_pu=float(g.soc_final_pu.mean()),solves=int(g.solves.sum()),
            solver_runtime_s=float(g.solver_runtime_s.sum()),max_solver_runtime_s=float(g.max_solver_runtime_s.max()),
            max_solver_violation=float(g.max_solver_violation.max()),forecast_fallback_points=int(g.forecast_fallback_points.sum()),
            solver_recoveries=int(g.solver_recoveries.sum()),status8_certified=int(g.status8_certified.sum()),other_status_certified=int(g.other_status_certified.sum()),analytic_zero=int(g.analytic_zero.sum()),initial_status4=int(g.initial_status4.sum()),initial_status9=int(g.initial_status9.sum()),
            equivalent_peak_certified=int(g.equivalent_peak_certified.sum()),lp_outer_certified=int(g.lp_outer_certified.sum()),lp_rounds=int(g.lp_rounds.sum()),max_recovery_gap=float(g.max_recovery_gap.max())))
    s=pd.DataFrame(rows)
    # Diagnostic Pareto set only, not an automated selection rule or tuning objective.
    x=s[['daily_peak_p95_kw','mean_exceedance_kwh','mean_throughput_kwh','mean_abs_terminal_delta_kwh']].to_numpy()
    s['pareto_nondominated']=[not (((x<=v+1e-8).all(axis=1)) & ((x<v-1e-8).any(axis=1))).any() for v in x]
    return s


def run(clean,forecast_report,out,candidates=GRID,all_days=False):
    out=Path(out)
    if out.exists(): raise FileExistsError(out)
    candidates=tuple(candidates)
    if not candidates or len(set(candidates))!=len(candidates): raise ValueError('Invalid candidate set')
    for h,q,r in candidates:
        if h not in (24,48,96): raise ValueError('Invalid horizon')
        MPCWeights(q,r)
    report=json.loads(Path(forecast_report).read_text(encoding='utf-8'))
    if sha(clean)!=report['input_sha256']: raise ValueError('Dataset hash mismatch with FORECAST-02')
    if set(report['source_sha256']) != {'forecasting.py','forecast_evaluation.py','forecast_adaptive.py','forecast_adaptive_evaluation.py'}:
        raise ValueError('Unexpected FORECAST-02 source set')
    for name,digest in report['source_sha256'].items():
        if sha(Path(__file__).with_name(name))!=digest: raise ValueError(f'Forecast source hash mismatch: {name}')
    if report['lambdas']['daily_adaptive']!={'load_kw':.97,'pv_kw':.91}:
        raise ValueError('Unexpected nominal predictor parameters')
    archive=load_development(clean); model=restore_model(archive,report)
    dates=tuple(t.strftime('%Y-%m-%d') for t in pd.date_range('2018-01-01','2018-12-31')) if all_days else PILOT_DAYS
    start=time.perf_counter(); daily=[]; traces=[]
    configs=[('baseline','baseline',None),('pv_only_80','reactive',None)] + [(config_name(c),'mpc',c) for c in candidates]
    max_h=max(c[0] for c in candidates)
    for i,day in enumerate(dates):
        prepared=prepare_day(archive,day,model,max_h)
        for name,policy,c in configs:
            x=simulate_day(prepared,policy,c)
            h,q,r=c if c else (None,None,None)
            daily.append(dict(local_date=day,configuration=name,configured_horizon=h,q_excess=q,r_effort=r,**day_metrics(x)))
            if day in TRACE_DAYS:
                x.insert(0,'configuration',name); x.insert(0,'local_date',day); traces.append(x)
        print(f'{i+1}/{len(dates)} {day}: {len(configs)} configurations complete',flush=True)
    d=pd.DataFrame(daily); s=summarize(d)
    out.mkdir(parents=True,exist_ok=False)
    d.to_csv(out/'daily_metrics.csv',index=False); s.to_csv(out/'summary.csv',index=False)
    pd.concat(traces,ignore_index=True).to_csv(out/'example_trajectories.csv',index=False)
    sources=('mpc_screening.py','mpc.py','bess_model.py','control_contract.py','reactive_control.py','forecasting.py','forecast_evaluation.py','forecast_adaptive.py','forecast_residuals.py')
    meta=dict(mode='all' if all_days else 'pilot',year=2018,holdout_year=2019,dates=list(dates),candidates=[list(c) for c in candidates],
        initial_soc=SOC0,threshold_kw=TH,bess_model=asdict(BessModel()),input_sha256=sha(clean),forecast_report_sha256=sha(forecast_report),
        source_sha256={n:sha(Path(__file__).with_name(n)) for n in sources},wall_s=time.perf_counter()-start,
        notes=['Same first zero action, daily SOC reset and actual inputs for all policies. Past 97 intervals available for subsequent forecast calls.',
        'No terminal restoration energy included in PCC; report terminal imbalance separately.',
        'Pilot calendar fixed by month, two DST dates and two prior functional examples; not a representative statistical sample.',
        'Forecasts are nominal and past-only; no uncertainty library, PLECS or 2019 scoring.',
        'All unsuccessful SLSQP statuses are eligible for recovery; exact zero-dispatch optima are logged separately. Numerical recoveries are logged and require a feasible near-optimal numerical convex LP lower-bound gap <= 1e-6 (including iterative outer approximation if needed); unrecovered failures stop run. No substitute policy. Pareto flags diagnostic only.'])
    (out/'screening_report.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print(s[['configuration','daily_peak_p95_kw','mean_exceedance_kwh','mean_throughput_kwh','mean_terminal_deficit_kwh','pareto_nondominated']].to_string(index=False))
    return d,s


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--clean',type=Path,default=ROOT/'results/eda/clean_15min.csv')
    p.add_argument('--forecast-report',type=Path,default=ROOT/'results/forecast/adaptive_validation/forecast_report.json')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--all-days',action='store_true')
    p.add_argument('--candidate',action='append',nargs=3,metavar=('H','QE','R'))
    a=p.parse_args()
    if a.all_days and not a.candidate: p.error('--all-days requires explicit --candidate H QE R (repeatable)')
    c=tuple((int(h),float(q),float(r)) for h,q,r in a.candidate) if a.candidate else GRID
    run(a.clean,a.forecast_report,a.out,c,a.all_days)

if __name__=='__main__': main()
