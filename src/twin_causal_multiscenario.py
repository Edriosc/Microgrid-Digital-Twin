"""DT-10: causal deterministic continuations on the exact DT09 donor prefixes.
Offline development only. Reuses audited DT08B seed42 peaks; no random control
sequence, no oracle information in the rollout, no 2019, no PLECS.
"""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from twin_multiscenario import sha, write_json, ROOT, MODES, TOL

STRATEGIES={'reactive_continuation':('MR','RR'),
            'mpc_continuation':('MM','RM'), 'pure':('MM','RR')}
BRANCHES={0.:('MR','RR'),1.:('MM','RM')}


def close(a,b,label):
    if not np.allclose(a,b,rtol=0,atol=TOL):
        raise RuntimeError(f'{label} mismatch: {a} != {b}')


def reference_grid(scenarios,sample,max_s):
    """Audit the recorded DT09 prefix independently of its outcome."""
    s=scenarios[scenarios.scenario_index.between(1,max_s)].copy()
    if s.duplicated(['sample_id','scenario_index','mode']).any(): raise ValueError('Duplicate scenario')
    for row in sample.itertuples(index=False):
        g=s[s.sample_id==row.sample_id]
        a=g[g['mode']=='pv_only'].sort_values('scenario_index')
        b=g[g['mode']=='grid_relaxed'].sort_values('scenario_index')
        if not len(a) or len(a)!=min(max_s,int(a.pool_size.iloc[0])) or list(a.scenario_index)!=list(range(1,len(a)+1)):
            raise ValueError('Incomplete DT09 prefix')
        if a.donor_index.duplicated().any() or len(b)!=len(a): raise ValueError('Duplicate or missing donor')
        for col in ('scenario_index','donor_index','scenario_seed','donor_issue_utc','donor_window_end_utc','pool_size','pool_level'):
            if not a[col].reset_index(drop=True).equals(b[col].reset_index(drop=True)): raise ValueError('Mode metadata mismatch '+col)
        close(g.first_mpc_kw,row.first_mpc_kw,'DT09 first MPC');close(g.first_reactive_kw,row.first_reactive_kw,'DT09 first reactive')
        if int(a.scenario_seed.iloc[0])!=42: raise ValueError('First donor must be seed42')
        start=pd.Timestamp(row.local_date,tz='America/Los_Angeles').tz_convert('UTC')
        if (pd.to_datetime(a.donor_window_end_utc,utc=True)>start).any(): raise ValueError('Future donor')
        for mode,h in g.groupby('mode'):
            close(h.historical_delta_kw,h.historical_delta_kw.iloc[0],'historical delta')
            close(h.mpc_kw-h.reactive_kw,h.delta_kw,'oracle delta')
    return s


def cached_seed42(row, refs, evaluations, metrics, probs):
    """Verify cached deterministic rollouts against recorded peaks/actions.
    Peak-only reuse does not imply rerunning the original legacy solver.
    """
    result=[]
    for p in probs:
        g=evaluations[(evaluations.sample_id==row.sample_id)&(evaluations.scenario_seed==42)&(evaluations.p_mpc==p)]
        f=metrics[(metrics.sample_id==row.sample_id)&(metrics.scenario_seed==42)&(metrics.p_mpc==p)]
        if len(g)!=2 or set(g['mode'])!=set(MODES) or len(f)!=2 or set(f.first_policy)!={'mpc','reactive'} or not g.n_pairs.eq(1).all() or not f.pair_id.eq(1).all():
            raise ValueError('Missing deterministic DT08B cache')
        for ev in g.itertuples(index=False):
            ref=refs.loc[ev.mode]
            for col in ('donor_issue_utc','donor_window_end_utc'):
                if pd.Timestamp(getattr(ev,col))!=pd.Timestamp(ref[col]): raise ValueError('Cache donor mismatch')
            close([ev.virtual_mpc_kw,ev.virtual_reactive_kw,ev.historical_delta_kw],[ref.mpc_kw,ref.reactive_kw,ref.historical_delta_kw],'DT08B oracle')
        for first,branch in zip(('mpc','reactive'),BRANCHES[p]):
            m=f[f.first_policy==first].iloc[0]
            close(m.first_reference_kw,getattr(row,'first_'+first+'_kw'),'cached first action')
            close(m.soc_initial_pu,row.soc_pu,'cached SOC');close(m.intervals,row.horizon,'cached horizon')
            close(g['mc_'+first+'_kw'],m.peak_kw,'cached peak')
            result.append(dict(sample_id=int(row.sample_id),scenario_index=1,branch=branch,
                origin='DT08B_seed42',new_mpc_solves=0,new_elapsed_s=0.,**m.drop(['sample_id','scenario_seed','p_mpc','pair_id','first_policy']).to_dict()))
    return pd.DataFrame(result)


def validate_metrics(f,row,refs,probs):
    expected={b for p in probs for b in BRANCHES[p]}
    if len(f)!=len(expected) or set(f.branch)!=expected: raise ValueError('Incomplete branches')
    if not np.isfinite(f[['peak_kw','soc_initial_pu','soc_min_pu','soc_max_pu','balance_residual_kwh','first_reference_kw']]).all().all(): raise ValueError('Nonfinite metrics')
    close(f.soc_initial_pu,row.soc_pu,'SOC initial');close(f.intervals,row.horizon,'horizon')
    if (f.soc_min_pu<.201-TOL).any() or (f.soc_max_pu>.899+TOL).any() or (f.balance_residual_kwh.abs()>TOL).any(): raise ValueError('Energy/SOC violation')
    for z in f.itertuples(index=False):
        first='mpc' if z.branch[0]=='M' else 'reactive'
        close(z.first_reference_kw,getattr(row,'first_'+first+'_kw'),'first reference')
        if z.peak_kw < max(row.peak_hist_kw,refs.loc['grid_relaxed',first+'_kw'])-TOL: raise ValueError('Peak below relaxed oracle')


def run_state(archive,forecaster,library,row,prev,refs,evaluations,metrics,probs):
    from twin_campaign import reconstruct
    from twin_uncertainty import nominal_at_boundary
    from twin_monte_carlo import evaluate_monte_carlo
    c,obs=reconstruct(archive,forecaster,row,prev)
    nominal=nominal_at_boundary(c,obs)
    close(nominal.net_kw.max(),row.peak_forecast_kw,'nominal peak')
    if len(nominal)!=row.horizon or nominal.index[0]!=pd.Timestamp(row.issue_utc): raise ValueError('Nominal grid mismatch')
    frames=[]
    for index,g in refs.groupby('scenario_index',sort=True):
        g=g.set_index('mode',verify_integrity=True);r=g.loc['pv_only']
        v=library.generate_development(nominal,seed=int(r.scenario_seed),episode_start=c.start)
        for key in ('donor_index','pool_size','pool_level','load_lower_clips','pv_lower_clips','pv_upper_clips'):
            if v.metadata[key]!=r[key]: raise ValueError('Replayed donor mismatch '+key)
        for key in ('donor_issue_utc','donor_window_end_utc'):
            if pd.Timestamp(v.metadata[key])!=pd.Timestamp(r[key]): raise ValueError('Replayed donor time mismatch')
        close((v.frame.load_kw-v.frame.pv_kw).max(),r.virtual_peak_kw,'scenario peak')
        if pd.Timestamp(v.metadata['donor_window_end_utc'])>c.start: raise ValueError('Future donor')
        if index==1:
            f=cached_seed42(row,g,evaluations,metrics,probs)
        else:
            parts=[]
            for p in probs:
                e=evaluate_monte_carlo(c,obs,v.frame,n=1,p=p,policy_seed=42,
                    recorded_first_refs=(float(row.first_mpc_kw),float(row.first_reactive_kw)))
                if e.mpc_solves!=int(p==1.)*2*(len(nominal)-1): raise ValueError('Unexpected solve count')
                m=e.metrics_frame().set_index('first_policy',verify_integrity=True).loc[['mpc','reactive']].reset_index(drop=True)
                m=m.drop(columns='pair_id');m['branch']=BRANCHES[p];m['sample_id']=int(row.sample_id);m['scenario_index']=int(index)
                m['origin']='DT10_causal';m['new_mpc_solves']=e.mpc_solves/2;m['new_elapsed_s']=e.elapsed_s/2
                parts.append(m)
            f=pd.concat(parts,ignore_index=True)
        validate_metrics(f,row,g,probs);frames.append(f)
    return pd.concat(frames,ignore_index=True)


def reduce_results(rollouts,refs,sample,sizes):
    """One comparison per state, strategy, prefix and historical oracle mode.
    Average branch peaks BEFORE choosing; do not average regrets by scenario.
    """
    if rollouts.duplicated(['sample_id','scenario_index','branch']).any(): raise ValueError('Duplicate branch')
    rows=[]
    for sid,g in rollouts.groupby('sample_id'):
        wide=g.pivot(index='scenario_index',columns='branch',values='peak_kw').sort_index()
        for mode,h in refs[refs.sample_id==sid].groupby('mode'):
            h=h.set_index('scenario_index').sort_index()
            if not wide.index.equals(h.index): raise ValueError('Missing scenario results')
            hist=float(h.historical_delta_kw.iloc[0]);base=max(0.,hist)
            for s in sizes:
                q=wide.iloc[:s];v=h.iloc[:s];vd=float(v.delta_kw.mean())
                # Same certified preference rule as DT09.
                vlo=float(v.delta_lower_kw.mean())
                virtual_regret=max(0.,-hist if vlo>TOL else hist)
                for name,(m,r) in STRATEGIES.items():
                    if m not in q or r not in q: continue
                    if q[[m,r]].isna().any().any(): raise ValueError('Incomplete branch pairs')
                    d=float((q[m]-q[r]).mean());choice='reactive' if d>TOL else 'mpc'
                    regret=max(0.,-hist if choice=='reactive' else hist)
                    rows.append(dict(sample_id=sid,mode=mode,strategy=name,requested_s=s,effective_s=len(q),
                        mean_mpc_kw=q[m].mean(),mean_reactive_kw=q[r].mean(),mean_delta_kw=d,
                        historical_delta_kw=hist,virtual_delta_kw=vd,selected=choice,
                        selection_regret_kw=regret,always_mpc_regret_kw=base,incremental_regret_kw=regret-base,
                        virtual_oracle_regret_kw=virtual_regret,incremental_vs_virtual_kw=regret-virtual_regret,
                        absolute_total_error_kw=abs(d-hist),absolute_continuation_error_kw=abs(d-vd),absolute_scenario_error_kw=abs(vd-hist),
                        reactive_beneficial=int(choice=='reactive' and hist>TOL),reactive_harmful=int(choice=='reactive' and hist< -TOL),reactive_neutral=int(choice=='reactive' and abs(hist)<=TOL),selects_reactive=int(choice=='reactive')))
    d=pd.DataFrame(rows).merge(sample[['sample_id','local_date','sample_weight']],on='sample_id',validate='many_to_one')
    summary=[]
    fields=('effective_s','selection_regret_kw','always_mpc_regret_kw','incremental_regret_kw','absolute_total_error_kw','absolute_continuation_error_kw','absolute_scenario_error_kw','selects_reactive','virtual_oracle_regret_kw','incremental_vs_virtual_kw')
    for (mode,strategy,s),g in d.groupby(['mode','strategy','requested_s']):
        if len(g)!=len(sample): raise ValueError('Missing state in aggregate')
        summary.append(dict(mode=mode,strategy=strategy,requested_s=s,states=len(g),days=g.local_date.nunique(),
            **{k:np.average(g[k],weights=g.sample_weight) for k in fields},
            **{k+'_count':int(g[k].sum()) for k in ('reactive_beneficial','reactive_harmful','reactive_neutral')}))
    return d,pd.DataFrame(summary)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for x in ('screening','campaign','multiscenario','out'):p.add_argument('--'+x,type=Path,required=True)
    p.add_argument('--max-scenarios',type=int,choices=(1,4,8),default=8)
    p.add_argument('--only-reactive',action='store_true');p.add_argument('--pilot',action='store_true');p.add_argument('--resume',action='store_true')
    p.add_argument('--clean',type=Path,default=ROOT/'results/eda/clean_15min.csv')
    p.add_argument('--forecast-report',type=Path,default=ROOT/'results/forecast/adaptive_validation/forecast_report.json')
    p.add_argument('--residual-report',type=Path,default=ROOT/'results/forecast/residuals/residual_report.json')
    p.add_argument('--library',type=Path,default=ROOT/'results/forecast/residuals/residual_library.npz')
    a=p.parse_args();probs=(0.,) if a.only_reactive else (0.,1.);sizes=tuple(s for s in (1,4,8) if s<=a.max_scenarios)
    from twin_screening import load_inputs
    cfg=json.loads((a.multiscenario/'config.json').read_text(encoding='utf-8'))
    if cfg['version']!='DT09-v1' or cfg['pilot'] or cfg['sample_size']!=239 or max(cfg['sizes'])<a.max_scenarios: raise ValueError('Expected completed DT09 campaign')
    for directory,key in ((a.screening,'screening_hashes'),(a.campaign,'campaign_hashes')):
        for name,h in cfg[key].items():
            if sha(directory/name)!=h: raise ValueError('Input hash mismatch: '+name)
    for name,h in cfg['source_hashes'].items():
        if sha(Path(__file__).with_name(name))!=h: raise ValueError('Source changed: '+name)
    def read(path):return pd.read_csv(path,float_precision='round_trip')
    sample=read(a.multiscenario/'samples.csv');original=read(a.campaign/'samples.csv')
    pd.testing.assert_frame_equal(sample,original,check_dtype=False,atol=1e-13,rtol=1e-13)
    if len(sample)!=239 or sample.sample_id.nunique()!=239:raise ValueError('Incomplete sample')
    if a.pilot:sample=sample.groupby('month',sort=True).head(1).copy()
    refs=reference_grid(read(a.multiscenario/'scenarios.csv'),sample,a.max_scenarios)
    refs=refs[refs.sample_id.isin(sample.sample_id)]
    evaluations=read(a.campaign/'evaluations.csv');metrics=read(a.campaign/'metrics.csv')
    archive,f,lib,prov=load_inputs(a.clean,a.forecast_report,a.residual_report,a.library,False)
    if prov!=cfg['data_provenance']:raise ValueError('Data provenance mismatch')
    config=dict(version='DT10-v1',pilot=a.pilot,only_reactive=a.only_reactive,sizes=list(sizes),sample_size=len(sample),
        dt09_hashes={n:sha(a.multiscenario/n) for n in ('config.json','samples.csv','scenarios.csv','decisions.csv')},
        dt08b_metrics_sha256=sha(a.campaign/'metrics.csv'),data_provenance=prov,source_hashes={**cfg['source_hashes'],Path(__file__).name:sha(__file__)},
        notes=['2018 offline; exact DT09 donors and frozen DT08A first actions. Seed42 deterministic metrics reused after audits.','Oracle used only for retrospective scoring and lower-bound checks. No scenario-specific future preview in causal controller.'])
    if a.out.exists():
        if not a.resume or json.loads((a.out/'config.json').read_text(encoding='utf-8'))!=config:raise ValueError('Resume configuration mismatch')
    else:
        a.out.mkdir(parents=True);write_json(a.out/'config.json',config);sample.to_csv(a.out/'samples.csv',index=False)
    (a.out/'cases').mkdir(exist_ok=True)
    b=read(a.screening/'boundaries.csv').set_index(['local_date','source_policy','boundary'],verify_integrity=True)
    frames=[]
    for j,row in enumerate(sample.itertuples(index=False),1):
        dest=a.out/'cases'/f'{int(row.sample_id):04d}';dest.mkdir(exist_ok=True);path=dest/'rollouts.csv';marker=dest/'complete.json'
        h=refs[refs.sample_id==row.sample_id]
        if marker.exists():
            if json.loads(marker.read_text(encoding='utf-8'))['sha256']!=sha(path):raise ValueError('Corrupt checkpoint')
            g=read(path)
        else:
            prev=b.loc[(row.local_date,row.source_policy,int(row.boundary)-1)].copy();prev['local_date']=row.local_date;prev['source_policy']=row.source_policy;prev['boundary']=int(row.boundary)-1
            t=time.perf_counter();g=run_state(archive,f,lib,row,prev,h,evaluations,metrics,probs)
            tmp=path.with_suffix('.tmp');g.to_csv(tmp,index=False);tmp.replace(path);write_json(marker,{'sha256':sha(path)})
            print(f'{j}/{len(sample)} id={row.sample_id} {row.local_date} k={row.boundary}: {time.perf_counter()-t:.2f}s, new MPC solves={int(g.new_mpc_solves.sum())}',flush=True)
        if set(g.sample_id)!={row.sample_id} or set(g.scenario_index)!=set(h.scenario_index):raise ValueError('Checkpoint identity mismatch')
        for index,z in g.groupby('scenario_index'):validate_metrics(z,row,h[h.scenario_index==index].set_index('mode'),probs)
        frames.append(g)
    rollouts=pd.concat(frames,ignore_index=True);d,s=reduce_results(rollouts,refs,sample,sizes)
    # Seed42 results must reproduce DT08B deterministic selectors.
    for name,pval in (('reactive_continuation',0.),('mpc_continuation',1.),('pure',1.)):
        z=d[(d.strategy==name)&(d.requested_s==1)]
        if len(z):
            e=z.merge(evaluations[evaluations.p_mpc==pval],on=['sample_id','mode'],validate='one_to_one')
            close(e.mean_delta_kw,e.pure_delta_kw if name=='pure' else e.mc_delta_kw,'DT08B S1 delta')
    for name,frame in [('rollouts',rollouts),('decisions',d),('summary',s)]:frame.to_csv(a.out/(name+'.csv'),index=False)
    print(s.to_string(index=False));print('New MPC solves:',int(rollouts.new_mpc_solves.sum()),'new rollout seconds:',rollouts.new_elapsed_s.sum())

if __name__=='__main__':main()
