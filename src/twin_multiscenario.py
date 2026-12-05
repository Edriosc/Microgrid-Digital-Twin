"""DT-09: nested exogenous scenarios, frozen DT08A actions, perfect continuation.
Offline diagnostic on the completed DT08B sample, never a real controller.
No Bernoulli continuations, no MPC re-solves. 2018 only.
"""
from pathlib import Path
import argparse
import hashlib
import json
import time
import numpy as np
import pandas as pd

SIZES = (0, 1, 4, 8, 16, 32)
MODES = ('pv_only', 'grid_relaxed')
KEY = ['local_date', 'boundary', 'issue_utc', 'source_policy']
TOL = 1e-7
ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def nested_scenarios(library, nominal, start, maximum):
    """Uniform distinct donor draws via rejection of repeat donor IDs.
    Keep seed42 first, preserve exact generator/clipping and chronological pool.
    Prefixes are nested; small pools are exhausted, not silently broadened.
    """
    if maximum < 1:
        return
    seen = set()
    target = None
    for seed in range(42, 42 + 100000):
        v = library.generate_development(nominal, seed=seed, episode_start=start)
        m = v.metadata
        if pd.Timestamp(m['donor_window_end_utc']) > start:
            raise RuntimeError('Future donor')
        if target is None:
            pool = int(m['pool_size']); level = m['pool_level']
            target = min(maximum, pool)
            if target < 1: raise ValueError('Empty donor pool')
        if int(m['pool_size']) != pool or m['pool_level'] != level:
            raise RuntimeError('Donor pool changed within issue')
        donor = int(m['donor_index'])
        if donor in seen:
            continue
        seen.add(donor)
        yield len(seen), v
        if len(seen) == target:
            return
    raise RuntimeError('Could not exhaust requested unique donor sample')


def oracle_record(twin, state, frame, m, r, mode):
    from twin_screening import oracle_fields
    return oracle_fields(twin, state, frame, m, r, mode)


def evaluate_state(archive, forecaster, library, row, prev, refs, maximum):
    from twin_campaign import reconstruct, close
    from twin_uncertainty import nominal_at_boundary
    from digital_twin import EnergyTwin
    c, obs = reconstruct(archive, forecaster, row, prev)
    nominal = nominal_at_boundary(c, obs)
    if len(nominal) != int(row.horizon) or nominal.index[0] != pd.Timestamp(row.issue_utc):
        raise RuntimeError('Nominal grid mismatch')
    close(nominal.net_kw.max(), row.peak_forecast_kw, 'nominal peak')
    twin = EnergyTwin(c.bess); state = twin.synchronize(obs)
    m, r = float(row.first_mpc_kw), float(row.first_reactive_kw)
    close([state.soc_pu, state.peak_kw], [row.soc_pu, row.peak_hist_kw], 'state')
    if abs(m-r) <= 1e-9: raise ValueError('Equal actions in selected sample')
    rows = []
    def evaluate(index, frame, meta):
        for mode in MODES:
            t = time.perf_counter()
            v = oracle_record(twin, state, frame, m, r, mode)
            elapsed = time.perf_counter()-t
            if index == 1:
                ref = refs.loc[('virtual', mode)]
                close([v['mpc_kw'], v['reactive_kw']], [ref.mpc_kw, ref.reactive_kw], 'DT08A seed42 oracle')
                if pd.Timestamp(meta['donor_issue_utc']) != pd.Timestamp(ref.donor_issue_utc):
                    raise RuntimeError('Seed42 donor mismatch')
            # Historical reference is consulted only after prospective evaluation.
            hist = refs.loc[('realized', mode)]
            rows.append(dict(sample_id=int(row.sample_id), scenario_index=index,
                trajectory='nominal' if index==0 else 'perturbed', mode=mode,
                first_mpc_kw=m, first_reactive_kw=r,
                donor_index=meta.get('donor_index'), scenario_seed=meta.get('seed'),
                donor_issue_utc=meta.get('donor_issue_utc'), donor_window_end_utc=meta.get('donor_window_end_utc'),
                pool_size=meta.get('pool_size'), pool_level=meta.get('pool_level'),
                load_lower_clips=meta.get('load_lower_clips'), pv_lower_clips=meta.get('pv_lower_clips'),
                pv_upper_clips=meta.get('pv_upper_clips'), virtual_peak_kw=float((frame.load_kw-frame.pv_kw).max()),
                historical_mpc_kw=float(hist.mpc_kw), historical_reactive_kw=float(hist.reactive_kw),
                historical_delta_kw=float(hist.delta_kw), historical_preference=hist.preference,
                elapsed_oracle_s=elapsed, **v))
    evaluate(0, nominal, {})
    for index, v in nested_scenarios(library, nominal, c.start, maximum):
        evaluate(index, v.frame, v.metadata)
    return pd.DataFrame(rows)


def reduce_prefixes(rows, sizes):
    """Average costs, then select; NOT average scenario-specific decisions.
    Use mean certified delta interval for numerical ties, MPC fallback.
    Each state has equal total scenario mass, regardless of its pool size.
    """
    result=[]
    for (sid, mode), g in rows.groupby(['sample_id','mode']):
        g=g.sort_values('scenario_index')
        if g.scenario_index.duplicated().any(): raise ValueError('Duplicate scenario')
        nom=g[g.scenario_index==0]; p=g[g.scenario_index>0]
        if len(nom)!=1 or list(p.scenario_index)!=list(range(1,len(p)+1)):
            raise ValueError('Noncontiguous scenario prefix')
        if len(p) and (p.donor_index.duplicated().any() or p.pool_size.nunique()!=1):
            raise ValueError('Duplicate donor or inconsistent pool')
        if max(sizes)>0 and (not len(p) or len(p)!=min(max(sizes),int(p.pool_size.iloc[0]))):
            raise ValueError('Incomplete donor sample')
        for size in sizes:
            q=nom if size==0 else p.iloc[:size]
            if not len(q): raise ValueError('Empty scenario prefix')
            h=float(q.historical_delta_kw.iloc[0]); d=float(q.delta_kw.mean())
            if not np.allclose(g.historical_delta_kw,h,atol=TOL,rtol=0): raise ValueError('Historical reference changed')
            lo=float(q.delta_lower_kw.mean()); hi=float(q.delta_upper_kw.mean())
            pref='reactive' if lo>TOL else 'mpc' if hi < -TOL else 'unresolved_or_tie'
            choice='reactive' if pref=='reactive' else 'mpc'
            regret=max(0.,h if choice=='mpc' else -h)
            base=max(0.,h)
            result.append(dict(sample_id=sid,mode=mode,requested_s=size,
                effective_s=0 if size==0 else len(q),pool_size=int(p.pool_size.iloc[0]) if len(p) else None,
                pool_exhausted=bool(size>0 and size>len(q)),
                mean_mpc_kw=q.mpc_kw.mean(),mean_reactive_kw=q.reactive_kw.mean(),mean_delta_kw=d,
                delta_lower_kw=lo,delta_upper_kw=hi,delta_sd_kw=q.delta_kw.std(ddof=1) if len(q)>1 else np.nan,
                historical_delta_kw=h,historical_preference=q.historical_preference.iloc[0],
                preference=pref,selected=choice,selection_regret_kw=regret,always_mpc_regret_kw=base,
                incremental_regret_kw=regret-base,absolute_scenario_error_kw=abs(d-h),
                reactive_beneficial=int(choice=='reactive' and h>TOL),reactive_harmful=int(choice=='reactive' and h< -TOL),
                reactive_neutral=int(choice=='reactive' and abs(h)<=TOL),
                selects_reactive=int(choice=='reactive'),agreement=int(pref==q.historical_preference.iloc[0]),
                elapsed_oracle_s=q.elapsed_oracle_s.sum()))
    return pd.DataFrame(result)


def aggregate(decisions, sample):
    e=decisions.merge(sample[['sample_id','local_date','sample_weight']],on='sample_id',validate='many_to_one')
    result=[]
    fields=['selection_regret_kw','always_mpc_regret_kw','incremental_regret_kw','absolute_scenario_error_kw',
            'selects_reactive','reactive_beneficial','reactive_harmful','reactive_neutral','agreement','effective_s','pool_exhausted']
    for (mode,s),g in e.groupby(['mode','requested_s']):
        w=g.sample_weight.to_numpy(float)
        result.append(dict(mode=mode,requested_s=s,states=len(g),days=g.local_date.nunique(),
            **{k:float(np.average(g[k],weights=w)) for k in fields},
            beneficial_count=int(g.reactive_beneficial.sum()),harmful_count=int(g.reactive_harmful.sum()),
            neutral_count=int(g.reactive_neutral.sum()),elapsed_oracle_s=float(g.elapsed_oracle_s.sum())))
    return pd.DataFrame(result)


def write_json(path,obj):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2),encoding='utf-8');tmp.replace(path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--screening',type=Path,required=True);p.add_argument('--campaign',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--pilot',action='store_true');p.add_argument('--resume',action='store_true')
    p.add_argument('--max-scenarios',type=int,choices=(1,4,8,16,32),default=32)
    p.add_argument('--clean',type=Path,default=ROOT/'results/eda/clean_15min.csv')
    p.add_argument('--forecast-report',type=Path,default=ROOT/'results/forecast/adaptive_validation/forecast_report.json')
    p.add_argument('--residual-report',type=Path,default=ROOT/'results/forecast/residuals/residual_report.json')
    p.add_argument('--library',type=Path,default=ROOT/'results/forecast/residuals/residual_library.npz')
    a=p.parse_args(); sizes=tuple(s for s in SIZES if s<=a.max_scenarios)
    from twin_screening import load_inputs
    from twin_sampling import eligible_population
    sc=json.loads((a.screening/'config.json').read_text(encoding='utf-8'))
    ca=json.loads((a.campaign/'config.json').read_text(encoding='utf-8'))
    if sc['version']!='DT08A-v1' or ca['version']!='DT08B-v2' or ca['sample_size']!=239 or ca['scenario_seeds']!=[42]:
        raise ValueError('Expected DT08A and completed reduced DT08B-v2')
    if sc['dates']!=list(pd.date_range('2018-01-01','2018-12-31').strftime('%Y-%m-%d')) or sc['scenario_seeds']!=[42]:
        raise ValueError('Expected annual 2018 DT08A')
    sh={n:sha(a.screening/n) for n in ('config.json','boundaries.csv','oracles.csv')}
    if sh!=ca['screening_hashes']: raise ValueError('Screening provenance mismatch')
    for name,h in sc['source_sha256'].items():
        if sha(Path(__file__).with_name(name))!=h: raise ValueError(f'DT08A source changed: {name}')
    for name in ('twin_sampling.py','twin_campaign.py','twin_monte_carlo.py'):
        if sha(Path(__file__).with_name(name))!=ca['source_hashes'][name]:
            raise ValueError(f'DT08B source changed: {name}')
    b=pd.read_csv(a.screening/'boundaries.csv',float_precision='round_trip');o=pd.read_csv(a.screening/'oracles.csv',float_precision='round_trip')
    sample=pd.read_csv(a.campaign/'samples.csv',float_precision='round_trip')
    mc=pd.read_csv(a.campaign/'evaluations.csv',float_precision='round_trip')
    if len(sample)!=239 or sample.sample_id.nunique()!=239 or len(mc)!=239*6 or mc.duplicated(['sample_id','scenario_seed','p_mpc','mode']).any() or set(mc.sample_id)!=set(sample.sample_id):
        raise ValueError('Incomplete reduced campaign')
    pop=eligible_population(b,o)
    from twin_sampling import sample_population
    expected=sample_population(pop,days_per_month=ca['days_per_month'],states_per_day=ca['states_per_day'],seed=ca['sample_seed'])
    pd.testing.assert_frame_equal(sample,expected,check_dtype=False,rtol=1e-13,atol=1e-13)
    if a.pilot: sample=sample.groupby('month',sort=True).head(1).copy()
    archive,f,lib,prov=load_inputs(a.clean,a.forecast_report,a.residual_report,a.library,False)
    if prov!=sc['data_provenance'] or prov!=ca['data_provenance']: raise ValueError('Data provenance mismatch')
    config=dict(version='DT09-v1',pilot=a.pilot,sizes=list(sizes),sample_size=len(sample),screening_hashes=sh,
        campaign_hashes={n:sha(a.campaign/n) for n in ('config.json','samples.csv','evaluations.csv')},data_provenance=prov,
        source_hashes={n:sha(Path(__file__).with_name(n)) for n in (*sc['source_sha256'],'twin_sampling.py','twin_campaign.py','twin_monte_carlo.py','twin_multiscenario.py')},
        notes=['2018 retrospective development; nominal and nested unique donors, first seed42; no MPC re-solves.',
               'Perfect future within each hypothetical scenario, not causal continuation.',
               'Small pools exhausted; effective sample size recorded. Pilot is smoke test, not representative.'])
    if a.out.exists():
        if not a.resume or json.loads((a.out/'config.json').read_text(encoding='utf-8'))!=config: raise ValueError('Resume configuration mismatch')
    else:
        a.out.mkdir(parents=True);write_json(a.out/'config.json',config);sample.to_csv(a.out/'samples.csv',index=False)
    (a.out/'cases').mkdir(exist_ok=True)
    bi=b.set_index(['local_date','source_policy','boundary'],verify_integrity=True)
    oi=o.set_index(KEY+['trajectory','mode'],verify_integrity=True).sort_index()
    frames=[]
    for j,row in enumerate(sample.itertuples(index=False),1):
        dest=a.out/'cases'/f'{int(row.sample_id):04d}';dest.mkdir(exist_ok=True)
        path=dest/'scenarios.csv'; marker=dest/'complete.json'
        if marker.exists():
            meta=json.loads(marker.read_text(encoding='utf-8'))
            if meta['sha256']!=sha(path): raise ValueError(f'Corrupt checkpoint {dest}')
            g=pd.read_csv(path,float_precision='round_trip')
        else:
            prev=bi.loc[(row.local_date,row.source_policy,int(row.boundary)-1)].copy()
            prev['local_date']=row.local_date;prev['source_policy']=row.source_policy;prev['boundary']=int(row.boundary)-1
            refs=oi.loc[tuple(getattr(row,k) for k in KEY)]
            t=time.perf_counter();g=evaluate_state(archive,f,lib,row,prev,refs,a.max_scenarios)
            reduce_prefixes(g,sizes) # audit before checkpoint
            tmp=dest/'scenarios.tmp';g.to_csv(tmp,index=False);tmp.replace(path);write_json(marker,{'sha256':sha(path)})
            print(f'{j}/{len(sample)} id={row.sample_id} {row.local_date} k={row.boundary}: {time.perf_counter()-t:.2f}s',flush=True)
        if set(g.sample_id)!={row.sample_id} or set(g['mode'])!=set(MODES): raise ValueError('Checkpoint identity mismatch')
        frames.append(g)
    scenarios=pd.concat(frames,ignore_index=True);decisions=reduce_prefixes(scenarios,sizes);summary=aggregate(decisions,sample)
    # Cross-check exact seed42 historical and virtual deltas against DT08B.
    v=decisions[decisions.requested_s==1].merge(mc[mc.p_mpc==.5],on=['sample_id','mode'],validate='one_to_one')
    if not np.allclose(v.mean_delta_kw,v.virtual_delta_kw,rtol=0,atol=TOL) or not np.allclose(v.historical_delta_kw_x,v.historical_delta_kw_y,rtol=0,atol=TOL):
        raise RuntimeError('DT08B seed42 comparison mismatch')
    base=mc.merge(sample[['sample_id','sample_weight']],on='sample_id',validate='many_to_one')
    references=[]
    for mode in MODES:
        g=base[base['mode']==mode]
        for p,label in ((0.,'reactive_continuation'),(.5,'bernoulli'),(1.,'mpc_continuation')):
            q=g[g.p_mpc==p]
            references.append(dict(mode=mode,strategy=label,states=len(q),selection_regret_kw=np.average(q.mc_selection_regret_kw,weights=q.sample_weight)))
        q=g[g.p_mpc==.5]
        for label in ('pure','always_mpc','always_reactive','conservative','virtual'):
            references.append(dict(mode=mode,strategy=label,states=len(q),selection_regret_kw=np.average(q[label+'_selection_regret_kw'],weights=q.sample_weight)))
    for name,frame in [('scenarios',scenarios),('decisions',decisions),('summary',summary),('references',pd.DataFrame(references))]:
        frame.to_csv(a.out/(name+'.csv'),index=False)
    print(summary.to_string(index=False))


if __name__=='__main__': main()
