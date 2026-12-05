"""Supplementary sensitivity: fixed-state causal replay, 2018 development only.

Same completed observations, same candidates, same donor identities. Alpha changes
ONLY the virtual exogenous trajectory. The real plant, MPC predictor and the
released supervisor are not modified. Reuse alpha=1 audited SUP02 branch peaks
when the reconstructed candidates match. No new PLECS calls or 2019 data.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from forecasting import SIGNALS, STEP
from forecast_uncertainty import VirtualTrajectory, PV_MAX_KW
from mpc_control import MPCController, TS_SIM, THRESHOLD
from digital_twin import EnergyTwin, TwinState
from reactive_control import decide as reactive_decide
from twin_rollout import REACTIVE
from twin_uncertainty import nominal_at_boundary
from twin_multiscenario import nested_scenarios
from supervisor import _evaluate_pair, select_expected_peak, ACTION_TOL_KW, PEAK_TOL_KW, MAX_SCENARIOS
from supervisor_experiments import ROOT, FROZEN_PROVENANCE, day_inputs, load_inputs, sha, write_json


def scaled_trajectory(nominal, virtual, alpha):
    """Scale RAW joint residuals before clipping (not clipped errors)."""
    if not np.isfinite(alpha) or alpha < 0:
        raise ValueError('Invalid residual multiplier')
    v = nominal[list(SIGNALS)].to_numpy(float)
    if virtual is None:
        if alpha != 0: raise ValueError('Only alpha=0 may omit a donor')
        errors = np.zeros_like(v)
        meta = dict(seed=None, donor_index=None, trajectory='nominal')
    else:
        if not virtual.frame.index.equals(nominal.index): raise ValueError('Grid mismatch')
        errors = virtual.frame[['sampled_load_error_kw','sampled_pv_error_kw']].to_numpy(float)
        meta = dict(virtual.metadata, trajectory='perturbed')
    raw = v + alpha*errors
    power = np.maximum(raw, 0.)
    power[:,1] = np.minimum(power[:,1], PV_MAX_KW)
    if alpha == 0:
        # The nominal predictor is already nonnegative. Do not clip its PV
        # ceiling anew: alpha=0 is precisely the unmodified nominal forecast.
        power = v.copy()
    f = pd.DataFrame(power, index=nominal.index, columns=SIGNALS)
    f['net_kw'] = f.load_kw-f.pv_kw
    delta = power-v
    meta.update(alpha=float(alpha), scaled_load_lower_clips=int((raw[:,0]<0).sum()),
                scaled_pv_lower_clips=int((raw[:,1]<0).sum()),
                scaled_pv_upper_clips=int((raw[:,1]>PV_MAX_KW).sum()) if alpha else 0,
                applied_net_mae_kw=float(np.mean(np.abs(delta[:,0]-delta[:,1]))),
                applied_load_mae_kw=float(np.mean(np.abs(delta[:,0]))),
                applied_pv_mae_kw=float(np.mean(np.abs(delta[:,1]))))
    return VirtualTrajectory(f,meta)


def read(path):
    return pd.read_csv(path, float_precision='round_trip')


def close(a,b,label,tol=1e-7):
    if not np.allclose(a,b,rtol=0,atol=tol):
        raise ValueError(f'{label} mismatch: {a} != {b}')


def validate_source(source, day, provenance):
    cfg = json.loads((source/'config.json').read_text(encoding='utf-8'))
    if cfg['version'] != 'SUP02-v1' or day not in cfg['dates'] or cfg['data_provenance'] != provenance:
        raise ValueError('Source campaign / provenance mismatch')
    if cfg['max_scenarios'] != MAX_SCENARIOS or cfg['peak_tolerance_kw'] != PEAK_TOL_KW or cfg['action_tolerance_kw'] != ACTION_TOL_KW:
        raise ValueError('Source supervisor configuration mismatch')
    for name, digest in cfg['source_sha256'].items():
        if sha(ROOT/'src'/name)!=digest: raise ValueError('Frozen source changed: '+name)
    dest = source/'days'/day/'supervisor'
    marker = json.loads((dest/'complete.json').read_text(encoding='utf-8'))
    if marker['local_date']!=day or marker['policy']!='supervisor': raise ValueError('Checkpoint identity mismatch')
    for name,digest in marker['sha256'].items():
        if sha(dest/name)!=digest: raise ValueError('Corrupt source: '+name)
    rows, branches = read(dest/'steps.csv'), read(dest/'scenarios.csv')
    if rows.boundary.duplicated().any() or list(rows.boundary)!=list(range(len(rows))): raise ValueError('Source boundaries incomplete')
    if branches.duplicated(['boundary','scenario_index','branch']).any(): raise ValueError('Duplicate source branches')
    return rows,branches


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--date',default='2018-11-28')
    p.add_argument('--source',type=Path,default=ROOT/'results/supervisor/SUP02_pilot')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--alpha',type=float,action='append',help='Extra multipliers; default 2. Alpha 0 and 1 always included.')
    p.add_argument('--recompute-reference',action='store_true',help='Recompute alpha=1 instead of reusing matching source peaks')
    p.add_argument('--clean',type=Path,default=ROOT/'results/eda/clean_15min.csv')
    p.add_argument('--forecast-report',type=Path,default=ROOT/'results/forecast/adaptive_validation/forecast_report.json')
    p.add_argument('--residual-report',type=Path,default=ROOT/'results/forecast/residuals/residual_report.json')
    p.add_argument('--library',type=Path,default=ROOT/'results/forecast/residuals/residual_library.npz')
    a=p.parse_args(); alphas=sorted(set([0.,1.,*(a.alpha if a.alpha is not None else [2.])]))
    if any(not np.isfinite(x) or x<0 for x in alphas): raise ValueError('Invalid alpha')
    archive,forecaster,lib,prov=load_inputs(a.clean,a.forecast_report,a.residual_report,a.library,False)
    if prov!=FROZEN_PROVENANCE: raise ValueError('Frozen inputs changed')
    rows,old=validate_source(a.source,a.date,prov)
    start,history,actual=day_inputs(archive,a.date)
    if not pd.DatetimeIndex(pd.to_datetime(rows.issue_utc,utc=True)).equals(actual.index): raise ValueError('Source issue grid mismatch')
    close(rows[list(SIGNALS)],actual[list(SIGNALS)],'Realized profiles',1e-9)
    c=MPCController(start,history,forecaster); twin=EnergyTwin(c.bess,THRESHOLD)
    state=TwinState(.6,0.); obs=None
    if not (lib.eligible & (lib.issues+96*STEP<=start)).any():
        raise ValueError('Choose a day with chronological donors; no comparison possible')
    a.out.mkdir(parents=True,exist_ok=False)
    write_json(a.out/'config.json',dict(version='SUP-sensitivity-v1',date=a.date,alphas=alphas,
        source=str(a.source),data_provenance=prov,max_scenarios=MAX_SCENARIOS,
        source_sha256=sha(__file__),reference_recomputed=a.recompute_reference,
        source_steps_sha256=sha(a.source/'days'/a.date/'supervisor'/'steps.csv'),
        notes=['Fixed states from released SUP02 supervisor. Sensitivity actions are NEVER applied to source plant.',
               'Alpha=0 one nominal trajectory; alpha>0 same chronological donors, raw errors scaled before clipping.',
               'MPC candidates and continuation predictor unchanged. No claim about realized daily peak for alternative alpha.']))
    decisions=[]; branch_rows=[]; t0=time.perf_counter()
    for k,row in enumerate(rows.itertuples(index=False)):
        issue=actual.index[k]
        close([state.soc_pu,state.peak_kw],[row.soc_before,row.peak_before_kw],'Source state')
        nominal=nominal_at_boundary(c,obs) if k else None
        m,ma=c.decide(obs); r=reactive_decide(obs,REACTIVE)
        drift=max(abs(m.p_ref_kw-row.sup_mpc_ref_kw),abs(r.p_ref_kw-row.sup_reactive_ref_kw))
        if drift>1e-7: raise RuntimeError(f'Candidate drift at {issue}: {drift} kW; investigate before comparison')
        distinct=bool(k and abs(m.p_ref_kw-r.p_ref_kw)>ACTION_TOL_KW)
        if bool(row.sup_effective_s>0)!=distinct:
            raise RuntimeError('Source equality/evaluation mismatch')
        donors=list(nested_scenarios(lib,nominal,start,MAX_SCENARIOS)) if distinct else []
        if distinct and len(donors)!=int(row.sup_effective_s): raise RuntimeError('Source donor count differs')
        if distinct:
            old_k=old[old.boundary==k]
            if len(old_k)!=2*len(donors): raise RuntimeError('Incomplete source branches')
            for index,virtual in donors:
                g=old_k[old_k.scenario_index==index].set_index('branch',verify_integrity=True)
                if set(g.index)!={'MM','RM'}: raise RuntimeError('Missing source branch')
                for col in ('donor_index','seed','pool_size','pool_level'):
                    if not g[col].eq(virtual.metadata[col]).all(): raise RuntimeError('Donor mismatch '+col)
                close(g.loc[['MM','RM'],'first_reference_kw'],[m.p_ref_kw,r.p_ref_kw],'Source branch references')
                close(g.soc_initial_pu,state.soc_pu,'Source branch SOC')
                if not g.horizon_intervals.eq(len(nominal)).all(): raise RuntimeError('Source horizon mismatch')
        for alpha in alphas:
            elapsed_start=time.perf_counter(); mp=[]; rp=[]; shifts=[]; solves=0
            reason='initial_zero' if not k else 'equal_references' if not distinct else 'evaluated'
            for index,virtual in ([(0,None)] if alpha==0 else donors) if distinct else []:
                v=scaled_trajectory(nominal,virtual,alpha)
                shifts.append(v.metadata['applied_net_mae_kw'])
                if alpha==1 and not a.recompute_reference and drift<=ACTION_TOL_KW:
                    g=old_k[old_k.scenario_index==index].set_index('branch')
                    peaks=[float(g.loc[b,'peak_kw']) for b in ('MM','RM')]
                    origin='verified_SUP02_cache'
                else:
                    ev=_evaluate_pair(c,twin,state,nominal,v,index,m,r,ma)
                    peaks=[ev.mpc.metrics['peak_kw'],ev.reactive.metrics['peak_kw']]
                    solves+=ev.mpc_solves; origin='new_causal_rollout'
                mp.append(peaks[0]);rp.append(peaks[1])
                branch_rows.append(dict(boundary=k,issue_utc=issue.isoformat(),alpha=alpha,
                    scenario_index=index,seed=v.metadata.get('seed'),donor_index=v.metadata.get('donor_index'),
                    mpc_peak_kw=peaks[0],reactive_peak_kw=peaks[1],delta_kw=peaks[0]-peaks[1],
                    applied_net_mae_kw=shifts[-1],origin=origin,
                    load_lower_clips=v.metadata['scaled_load_lower_clips'],
                    pv_lower_clips=v.metadata['scaled_pv_lower_clips'],pv_upper_clips=v.metadata['scaled_pv_upper_clips']))
            selected,qm,qr,delta=select_expected_peak(mp,rp) if distinct else ('mpc',None,None,None)
            if alpha==1 and distinct and not a.recompute_reference and drift<=ACTION_TOL_KW:
                close([qm,qr,delta],[row.sup_q_mpc_kw,row.sup_q_reactive_kw,row.sup_delta_kw],'Source expected peaks')
                if selected!=row.sup_selected: raise RuntimeError('Source selection mismatch')
            # Realized forecast errors are retrospective diagnostics, computed
            # only AFTER the candidate decision and virtual evaluation.
            decisions.append(dict(boundary=k,issue_utc=issue.isoformat(),alpha=alpha,distinct=distinct,
                reason=reason,selected=selected,source_selected=row.sup_selected,
                mpc_ref_kw=m.p_ref_kw,reactive_ref_kw=r.p_ref_kw,
                selected_ref_kw=m.p_ref_kw if selected=='mpc' else r.p_ref_kw,
                soc_pu=state.soc_pu,historical_peak_kw=state.peak_kw,horizon=len(nominal) if k else 0,
                q_mpc_kw=qm,q_reactive_kw=qr,delta_kw=delta,effective_trajectories=len(mp),
                mean_applied_net_mae_kw=float(np.mean(shifts)) if shifts else None,
                candidate_drift_kw=drift,new_virtual_mpc_solves=solves,elapsed_s=time.perf_counter()-elapsed_start))
        # Only advance along the original source trajectory, never the sensitivity actions.
        tr=twin.step(state,float(row.p_ref_kw),*actual.iloc[k][list(SIGNALS)].to_numpy(float))
        state=tr.after; close([state.soc_pu,state.peak_kw],[row.soc_after,row.peak_after_kw],'Source transition')
        obs=tr.observation((k+1)*TS_SIM,(issue+STEP).to_pydatetime())
        if distinct:
            print(f'{a.date} boundary {k}: '+', '.join(f"alpha={d['alpha']:g}: {d['selected']}" for d in decisions[-len(alphas):]),flush=True)
        # Preserve completed boundary results during long execution.
        pd.DataFrame(decisions).to_csv(a.out/'decisions.csv',index=False)
        pd.DataFrame(branch_rows).to_csv(a.out/'pairs.csv',index=False)
        write_json(a.out/'progress.json',dict(completed_boundaries=k+1,requested_boundaries=len(rows),complete=False))
    d=pd.DataFrame(decisions); eligible=d[d.distinct].copy(); base=eligible[eligible.alpha==1].set_index('boundary').selected
    summary=[]
    for alpha,g in d.groupby('alpha'):
        h=g[g.distinct].set_index('boundary'); n=len(h)
        summary.append(dict(alpha=alpha,all_boundaries=len(g),distinct_boundaries=n,
            mpc_selected_distinct=int(h.selected.eq('mpc').sum()),reactive_selected_distinct=int(h.selected.eq('reactive').sum()),
            reactive_fraction_distinct=float(h.selected.eq('reactive').mean()) if n else None,
            changed_vs_alpha1=int(h.selected.ne(base.reindex(h.index)).sum()),
            mean_delta_kw=float(h.delta_kw.mean()) if n else None,
            mean_applied_net_mae_kw=float(h.mean_applied_net_mae_kw.mean()) if n else None,
            virtual_mpc_solves=int(g.new_virtual_mpc_solves.sum()),elapsed_s=float(g.elapsed_s.sum())))
    s=pd.DataFrame(summary);s.to_csv(a.out/'summary.csv',index=False)
    write_json(a.out/'progress.json',dict(completed_boundaries=len(rows),requested_boundaries=len(rows),complete=True,elapsed_s=time.perf_counter()-t0))
    print(s.to_string(index=False),flush=True)

if __name__=='__main__': main()
