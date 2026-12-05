"""DT-08B: stratified paired-MC campaign on frozen DT-08A source states.

2018 only. Sample design independent of outcomes. One virtual trajectory per
state/seed, shared by all continuation policies. Multiple seeds are sensitivity
experiments, not multiple scenarios in the deployed controller. Offline oracle
references and retrospective errors never enter candidate computation.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd

from forecasting import STEP, SIGNALS
from forecast_evaluation import ROOT, sha
from mpc_control import MPCController, HISTORY, TS_SIM
from twin_screening import dates_for_day, load_inputs, oracle_fields, ACTION_TOL
from twin_uncertainty import nominal_at_boundary
from twin_monte_carlo import evaluate_monte_carlo
from twin_rollout import REACTIVE
from reactive_control import decide
from digital_twin import EnergyTwin, TwinState
from twin_oracle import MODES, AUDIT_TOL
from twin_sampling import KEY, eligible_population, sample_population, coverage_table

TOL=1e-7
# Exact released v1 sources, LF and CRLF representations. No unrelated
# change in configuration or dependency is accepted by migration.
V1_HASHES={
    'twin_campaign.py': {'c2534b298672694f0ca19c912a8f886cb1aa5605b1604cdbb2bc5bbb17bb4fb6','5ad6ac25ef153ea20e80b68956a792cae2ca62188698eb5dde3db82ef6ec0902'},
    'twin_monte_carlo.py': {'67d3efe7371206199e2133f00882e6cefa62ed4c57e7df5ff98cbdab5298de29','68b8260f8330f0121a13826c15b65a45ae684a2b4ea150dfe9778f053a31bc54'},
}
PROTOCOL='recorded_DT08A_v2'
LEGACY_PROTOCOL='recomputed_verified_v1'



def close(a,b,label,tol=TOL):
    if not np.allclose(a,b,rtol=0,atol=tol):
        raise RuntimeError(f'{label} mismatch: {a} != {b}')


def reconstruct(archive,forecaster,row,prev):
    """Exact pre-decision history: last observation NOT yet inserted by MPC.
    No prefix reoptimization, no future load or PV read by this function.
    """
    start,idx=dates_for_day(row.local_date)
    k=int(row.boundary); issue=pd.Timestamp(row.issue_utc)
    if not 1<=k<len(idx) or idx[k]!=issue or prev.local_date!=row.local_date or prev.source_policy!=row.source_policy or int(prev.boundary)!=k-1:
        raise ValueError('Invalid state or predecessor')
    initial=archive.reindex(pd.date_range(start-HISTORY*STEP,periods=HISTORY,freq=STEP))[list(SIGNALS)]
    c=MPCController(start,initial,forecaster)
    # At k=1 the zero-action midnight call left history unchanged. At k>1,
    # MPC has consumed interval starts through issue-2*STEP inclusive.
    c.history=archive.reindex(pd.date_range(issue-(HISTORY+1)*STEP,periods=HISTORY,freq=STEP))[list(SIGNALS)].copy()
    c.k=k
    power=archive.loc[issue-STEP,list(SIGNALS)].to_numpy(float)
    close(power,[prev.actual_load_kw,prev.actual_pv_kw],'completed interval powers')
    twin=EnergyTwin(c.bess)
    tr=twin.step(TwinState(float(prev.soc_pu),float(prev.peak_hist_kw)),float(prev.applied_kw),*power)
    close([tr.after.soc_pu,tr.after.peak_kw,tr.pcc_kw],[row.soc_pu,row.peak_hist_kw,prev.pcc_kw],'reconstructed state')
    obs=tr.observation(k*TS_SIM,issue.to_pydatetime())
    close(obs.net_kw,row.observed_net_kw,'observed net')
    close(decide(obs,REACTIVE).p_ref_kw,row.first_reactive_kw,'reactive candidate')
    return c,obs


def preference(d):
    return 'mpc' if d < -AUDIT_TOL else 'reactive' if d>AUDIT_TOL else 'unresolved_or_tie'


def select(d):
    # Diagnostic tie rule, not the final supervisor design.
    return 'reactive' if d>AUDIT_TOL else 'mpc'


def issue_policy_seed(base, issue):
    # Common across source states and scenario seeds at an issue, independent
    # streams across issues. Preserve pairing within each Monte Carlo run.
    return int.from_bytes(hashlib.sha256(f'{base}|{pd.Timestamp(issue).isoformat()}'.encode()).digest()[:8], 'little')


def evaluate_state(archive,forecaster,library,row,prev,refs,*,seed,n,policy_seed,p=.5):
    c,obs=reconstruct(archive,forecaster,row,prev)
    nominal=nominal_at_boundary(c,obs)
    if len(nominal)!=row.horizon: raise RuntimeError('Horizon mismatch')
    virtual=library.generate_development(nominal,seed=seed,episode_start=c.start)
    meta=virtual.metadata
    if pd.Timestamp(meta['donor_window_end_utc'])>c.start: raise RuntimeError('Future donor')
    # Validate identical scenario in DT08A for seed 42; both oracle modes.
    twin=EnergyTwin(c.bess); state=twin.synchronize(obs)
    m=float(row.first_mpc_kw);r=float(row.first_reactive_kw)
    if abs(m-r)<=ACTION_TOL: raise ValueError('Equal candidates in sample')
    records=[]; pairs=[]; metrics=[]
    vo={mode:oracle_fields(twin,state,virtual.frame,m,r,mode) for mode in MODES}
    for mode in MODES:
        if seed==42:
            vref=refs.loc[('virtual',mode)]
            close([vo[mode]['mpc_kw'],vo[mode]['reactive_kw']],[vref.mpc_kw,vref.reactive_kw],'seed42 oracle')
            if pd.Timestamp(vref.donor_issue_utc)!=pd.Timestamp(meta['donor_issue_utc']): raise RuntimeError('Donor mismatch')
    # The same virtual profile and same candidates are reused for p=0,.5,1.
    ev={}
    stream_seed=issue_policy_seed(policy_seed,row.issue_utc)
    for prob,count in ((0.,1),(p,n),(1.,1)):
        e=evaluate_monte_carlo(c,obs,virtual.frame,n=count,p=prob,policy_seed=stream_seed,
                               recorded_first_refs=(m,r))
        close([e.pairs[0].mpc.first_decision.p_ref_kw,e.pairs[0].reactive.first_decision.p_ref_kw],[m,r],'MPC/MC candidates')
        f=e.metrics_frame(); d=e.paired_differences(); summary=e.summary().set_index('metric'); pk=summary.loc['peak_kw']
        for label in ('mpc','reactive'):
            minimum=f.loc[f.first_policy==label,'peak_kw'].min()
            if minimum < vo['grid_relaxed'][label+'_kw']-TOL:
                raise RuntimeError('MC violates relaxed oracle lower bound')
        ev[prob]=(e,pk)
        for frame,store in ((d,pairs),(f,metrics)):
            frame=frame.copy();frame.insert(0,'p_mpc',prob);frame.insert(0,'scenario_seed',seed);frame.insert(0,'sample_id',int(row.sample_id));store.append(frame)
    # Pure-policy supervisor selects between MM (p=1) and RR (p=0).
    pure_delta=float(ev[1.][1].mean_mpc-ev[0.][1].mean_reactive)
    for prob,(e,pk) in ev.items():
        mc=float(pk.mean_difference)
        for mode in MODES:
            hist=refs.loc[('realized',mode)]; v=vo[mode]; hd=float(hist.delta_kw);vd=float(v['delta_kw'])
            rec=dict(sample_id=int(row.sample_id),scenario_seed=seed,p_mpc=prob,n_pairs=int(pk.n),mode=mode,policy_stream_seed=stream_seed,
                first_action_protocol=PROTOCOL,
                horizon=len(nominal),donor_issue_utc=meta['donor_issue_utc'],donor_window_end_utc=meta['donor_window_end_utc'],
                pool_size=meta['pool_size'],pool_level=meta['pool_level'],
                mc_mpc_kw=float(pk.mean_mpc),mc_reactive_kw=float(pk.mean_reactive),mc_delta_kw=mc,
                mc_paired_sd=pk.paired_sd,mc_paired_se=pk.paired_se,mc_positive=int(pk.positive),mc_negative=int(pk.negative),mc_ties=int(pk.ties),
                historical_mpc_kw=float(hist.mpc_kw),historical_reactive_kw=float(hist.reactive_kw),historical_delta_kw=hd,historical_preference=hist.preference,
                virtual_mpc_kw=v['mpc_kw'],virtual_reactive_kw=v['reactive_kw'],virtual_delta_kw=vd,virtual_preference=v['preference'],
                mc_preference=preference(mc),mc_selected=select(mc),virtual_selected='reactive' if v['preference']=='reactive' else 'mpc',pure_delta_kw=pure_delta,pure_selected=select(pure_delta),
                continuation_error_kw=mc-vd,scenario_error_kw=vd-hd,total_error_kw=mc-hd,
                mpc_solves=e.mpc_solves,elapsed_rollout_s=e.elapsed_s)
            for name,choice in [('mc',select(mc)),('virtual',rec['virtual_selected']),('pure',select(pure_delta)),('always_mpc','mpc'),('always_reactive','reactive'),('conservative','mpc' if m<r else 'reactive')]:
                rec[name+'_selection_regret_kw']=max(0.,hd if choice=='mpc' else -hd)
            records.append(rec)
    return pd.DataFrame(records),pd.concat(pairs,ignore_index=True),pd.concat(metrics,ignore_index=True)


def aggregate(evaluations,sample):
    """Descriptive weighted means (Hájek); average within state across seeds.
    No iid confidence interval; day/block resampling is DT-08C.
    """
    e=evaluations.merge(sample[['sample_id','sample_weight','local_date','source_policy']],on='sample_id',validate='many_to_one')
    records=[]
    fields=['mc_delta_kw','historical_delta_kw','virtual_delta_kw','continuation_error_kw','scenario_error_kw','total_error_kw',
            *[x+'_selection_regret_kw' for x in ('mc','virtual','pure','always_mpc','always_reactive','conservative')]]
    for (p,mode),g in e.groupby(['p_mpc','mode']):
        g=g.copy();g['agreement']=(g.mc_preference==g.historical_preference).astype(float)
        g['absolute_continuation_error_kw']=g.continuation_error_kw.abs();g['absolute_scenario_error_kw']=g.scenario_error_kw.abs()
        g['mc_selects_reactive']=(g.mc_selected=='reactive').astype(float)
        cols=fields+['agreement','absolute_continuation_error_kw','absolute_scenario_error_kw','mc_selects_reactive']
        by=g.groupby('sample_id')[cols].mean().join(sample.set_index('sample_id')[['sample_weight','local_date']])
        records.append(dict(p_mpc=p,mode=mode,states=len(by),days=by.local_date.nunique(),scenario_evaluations=len(g),
            **{x:float(np.average(by[x],weights=by.sample_weight)) for x in cols}))
    return pd.DataFrame(records)


def migrate_v1(out, old, config, sample):
    """Verify every legacy checkpoint before atomically updating its config.

    Earlier pairs were already checked by v1 at TOL; re-check the actual
    per-realization first references, identities and hashes. Do not modify
    any checkpoint, and keep the exact original configuration as evidence.
    """
    if old.get('version')!='DT08B-v1' or config.get('version')!='DT08B-v2':
        raise ValueError('Expected v1 -> v2 migration')
    expected=json.loads(json.dumps(config));expected['version']='DT08B-v1'
    expected.pop('first_action_protocol')
    for name,allowed in V1_HASHES.items():
        h=old.get('source_hashes',{}).get(name)
        if h not in allowed: raise ValueError(f'Unknown released v1 source: {name}: {h}')
        expected['source_hashes'][name]=h
    if expected!=old: raise ValueError('Legacy config differs beyond the approved code patch')
    stored=pd.read_csv(out/'samples.csv',float_precision='round_trip')
    pd.testing.assert_frame_equal(stored,sample,check_dtype=False,rtol=1e-13,atol=1e-13)
    records=[]; indexed=sample.set_index('sample_id')
    valid={f'{sid:04d}_s{seed}':(sid,seed) for sid in indexed.index for seed in config['scenario_seeds']}
    for marker_path in sorted((out/'cases').glob('*/complete.json')):
        dest=marker_path.parent
        if dest.name not in valid: raise ValueError(f'Unexpected checkpoint {dest}')
        sid,seed=valid[dest.name]; row=indexed.loc[sid]
        marker=json.loads(marker_path.read_text(encoding='utf-8'))
        if set(marker['files'])!={'evaluations.csv','paired_differences.csv','metrics.csv'}:
            raise ValueError(f'Unexpected checkpoint files {dest}')
        for name,h in marker['files'].items():
            if sha(dest/name)!=h: raise ValueError(f'Corrupt checkpoint {dest/name}')
        f=pd.read_csv(dest/'metrics.csv',float_precision='round_trip')
        e=pd.read_csv(dest/'evaluations.csv',float_precision='round_trip')
        d=pd.read_csv(dest/'paired_differences.csv',float_precision='round_trip')
        for frame in (f,e,d):
            if not len(frame) or not (frame.sample_id.eq(sid)&frame.scenario_seed.eq(seed)).all():
                raise ValueError(f'Checkpoint identity mismatch {dest}')
        counts={0.:1,float(config['p']):config['n'],1.:1}
        if len(f)!=2*sum(counts.values()) or len(d)!=sum(counts.values()) or len(e)!=len(counts)*len(MODES):
            raise ValueError(f'Checkpoint size mismatch {dest}')
        if set(f.p_mpc)!=set(counts) or set(d.p_mpc)!=set(counts) or set(e.p_mpc)!=set(counts):
            raise ValueError(f'Checkpoint probability mismatch {dest}')
        errors=[]
        for prob,n in counts.items():
            g=f[f.p_mpc==prob];dd=d[d.p_mpc==prob];ee=e[e.p_mpc==prob]
            if set(ee['mode'])!=set(MODES) or len(ee)!=len(MODES) or set(dd.pair_id)!=set(range(1,n+1)) or len(dd)!=n:
                raise ValueError(f'Checkpoint pair/mode mismatch {dest}')
            for label,ref in [('mpc',row.first_mpc_kw),('reactive',row.first_reactive_kw)]:
                q=g[g.first_policy==label]
                if len(q)!=n or set(q.pair_id)!=set(range(1,n+1)):
                    raise ValueError(f'Checkpoint pair mismatch {dest}')
                vals=q.first_reference_kw.to_numpy(float)
                close(vals,ref,f'{dest.name} {label} legacy first reference')
                errors.extend(abs(vals-ref))
        records.append(dict(checkpoint=dest.name,sample_id=int(sid),scenario_seed=int(seed),max_reference_difference_kw=float(max(errors))))
    audit=dict(from_version=old['version'],to_version=config['version'],legacy_checkpoints=records,
        max_reference_difference_kw=max((r['max_reference_difference_kw'] for r in records),default=0.),
        original_config=old,notes='Legacy checkpoints preserved byte-for-byte; first references audited against DT08A at original 1e-7 kW tolerance. New checkpoints use exact frozen references. Continuations unchanged.')
    temp=out/'migration_v1_to_v2.tmp';temp.write_text(json.dumps(audit,indent=2),encoding='utf-8');temp.replace(out/'migration_v1_to_v2.json')
    temp=out/'config.v2.tmp';temp.write_text(json.dumps(config,indent=2),encoding='utf-8');temp.replace(out/'config.json')
    print(f'Migrated {len(records)} verified checkpoints; max first reference error {audit["max_reference_difference_kw"]:.3g} kW',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--screening',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--pilot',action='store_true');p.add_argument('--resume',action='store_true')
    p.add_argument('--migrate-v1',action='store_true',help='Audit existing v1 checkpoints and resume with frozen first actions')
    p.add_argument('--days-per-month',type=int,default=10);p.add_argument('--states-per-day',type=int,default=4)
    p.add_argument('--n',type=int,default=16);p.add_argument('--seed',type=int,default=42);p.add_argument('--policy-seed',type=int,default=42)
    p.add_argument('--scenario-seed',type=int,action='append')
    p.add_argument('--clean',type=Path,default=ROOT/'results/eda/clean_15min.csv')
    p.add_argument('--forecast-report',type=Path,default=ROOT/'results/forecast/adaptive_validation/forecast_report.json')
    p.add_argument('--residual-report',type=Path,default=ROOT/'results/forecast/residuals/residual_report.json')
    p.add_argument('--library',type=Path,default=ROOT/'results/forecast/residuals/residual_library.npz')
    a=p.parse_args(); seeds=tuple(a.scenario_seed or ([42] if a.pilot else [42,43,44]));n=4 if a.pilot else a.n
    if n<1 or a.policy_seed<0 or len(set(seeds))!=len(seeds) or min(seeds)<0: raise ValueError('Invalid MC parameters')
    cfg=json.loads((a.screening/'config.json').read_text(encoding='utf-8'))
    if cfg['version']!='DT08A-v1' or cfg['dates']!=list(pd.date_range('2018-01-01','2018-12-31').strftime('%Y-%m-%d')) or cfg['scenario_seeds']!=[42]:
        raise ValueError('Expected complete DT08A annual campaign seed42')
    for name,h in cfg['source_sha256'].items():
        if sha(Path(__file__).with_name(name))!=h: raise ValueError(f'DT08A source changed: {name}')
    b=pd.read_csv(a.screening/'boundaries.csv',float_precision='round_trip');o=pd.read_csv(a.screening/'oracles.csv',float_precision='round_trip')
    if len(b)!=70080 or b.local_date.nunique()!=365: raise ValueError('Incomplete annual boundaries')
    pop=eligible_population(b,o)
    sample=sample_population(pop,days_per_month=1 if a.pilot else a.days_per_month,states_per_day=a.states_per_day,seed=a.seed)
    archive,f,lib,prov=load_inputs(a.clean,a.forecast_report,a.residual_report,a.library,False)
    if prov!=cfg['data_provenance']: raise ValueError('DT08A data provenance mismatch')
    config=dict(version='DT08B-v2',first_action_protocol=PROTOCOL,pilot=a.pilot,n=n,p=.5,scenario_seeds=list(seeds),sample_seed=a.seed,policy_seed=a.policy_seed,
        days_per_month=1 if a.pilot else a.days_per_month,states_per_day=a.states_per_day,population=len(pop),sample_size=len(sample),
        screening_hashes={name:sha(a.screening/name) for name in ('config.json','boundaries.csv','oracles.csv')},data_provenance=prov,
        source_hashes={name:sha(Path(__file__).with_name(name)) for name in (*cfg['source_sha256'],'twin_sampling.py','twin_campaign.py','twin_monte_carlo.py')},
        notes=['One virtual scenario per state and seed; p=0/1 deterministic with one pair; p=.5 uses n pairs.','Tie selects MPC only for diagnostic regret. Issue-specific policy seed shared across scenarios and source states.','Weights are inverse two-stage inclusion probabilities; no iid inference.'])
    if a.migrate_v1 and (not a.resume or not a.out.exists()):
        raise ValueError('--migrate-v1 requires --resume and an existing v1 output')
    if a.out.exists():
        old=json.loads((a.out/'config.json').read_text(encoding='utf-8'))
        if not a.resume: raise ValueError('Output exists; use --resume')
        if old!=config:
            if not a.migrate_v1: raise ValueError('Resume mismatch; use --migrate-v1 only for the released v1 campaign')
            migrate_v1(a.out,old,config,sample)
    else:
        a.out.mkdir(parents=True);(a.out/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8');sample.to_csv(a.out/'samples.csv',index=False)
    coverage_table(pop,sample).to_csv(a.out/'sampling_coverage.csv',index=False)
    stored=pd.read_csv(a.out/'samples.csv',float_precision='round_trip')
    pd.testing.assert_frame_equal(stored,sample,check_dtype=False,rtol=1e-13,atol=1e-13)
    parts=a.out/'cases';parts.mkdir(exist_ok=True)
    bx=b.set_index(KEY,drop=False);ox=o.set_index(KEY).sort_index();done=[]
    for i,row in enumerate(sample.itertuples(index=False),1):
        prev=bx.loc[(row.local_date,row.boundary-1,row.source_policy)]
        refs=ox.loc[(row.local_date,row.boundary,row.source_policy)].set_index(['trajectory','mode'])
        for seed in seeds:
            dest=parts/f'{row.sample_id:04d}_s{seed}'
            if (dest/'complete.json').exists():
                marker=json.loads((dest/'complete.json').read_text(encoding='utf-8'))
                for name,h in marker['files'].items():
                    if sha(dest/name)!=h: raise ValueError(f'Corrupt checkpoint {dest/name}')
                done.append(dest);continue
            t=time.perf_counter();frames=evaluate_state(archive,f,lib,row,prev,refs,seed=seed,n=n,policy_seed=a.policy_seed)
            dest.mkdir(exist_ok=True);files={}
            for name,frame in zip(('evaluations.csv','paired_differences.csv','metrics.csv'),frames):
                frame.to_csv(dest/name,index=False);files[name]=sha(dest/name)
            temp=dest/'complete.tmp';temp.write_text(json.dumps(dict(files=files,elapsed_s=time.perf_counter()-t)),encoding='utf-8');temp.replace(dest/'complete.json');done.append(dest)
            print(f'{i}/{len(sample)} {row.local_date} k={row.boundary} {row.source_policy} seed={seed}: {time.perf_counter()-t:.2f}s',flush=True)
    for name in ('evaluations.csv','paired_differences.csv','metrics.csv'):
        result=pd.concat([pd.read_csv(d/name) for d in done],ignore_index=True)
        if name=='evaluations.csv': result['first_action_protocol']=result['first_action_protocol'].fillna(LEGACY_PROTOCOL) if 'first_action_protocol' in result else LEGACY_PROTOCOL
        result.to_csv(a.out/name,index=False)
    summary=aggregate(pd.read_csv(a.out/'evaluations.csv'),sample);summary.to_csv(a.out/'summary.csv',index=False)
    print(summary.to_string(index=False));print(f'Outputs: {a.out}')

if __name__=='__main__': main()
