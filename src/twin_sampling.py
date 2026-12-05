"""DT-08B: two-stage probability sample of eligible 2018 state/issue rows.

Months are strata, days are clusters, and occupied six-hour windows within a
sampled day are strata. Never select by oracle preference or realized regret.
All eligible rows have positive inclusion probability with >=4 states/day.
"""
import numpy as np
import pandas as pd

KEY = ['local_date','boundary','source_policy']


def eligible_population(boundaries, oracles):
    if boundaries.duplicated(KEY).any():
        raise ValueError('Duplicate boundary key')
    if not boundaries.local_date.astype(str).str.fullmatch(r'2018-\d\d-\d\d').all():
        raise ValueError('Expected 2018 development only')
    if not boundaries.source_policy.isin(['mpc','reactive']).all():
        raise ValueError('Unknown source policy')
    b = boundaries.loc[~boundaries.same_action & boundaries.virtual_status.eq('evaluated')].copy()
    if not len(b) or (b.boundary<=0).any():
        raise ValueError('No valid noninitial eligible population')
    for kind in ('realized','virtual'):
        for mode in ('pv_only','grid_relaxed'):
            o = oracles.loc[(oracles.trajectory==kind)&(oracles['mode']==mode)]
            if kind=='virtual': o=o[o.scenario_seed==42]
            if o.duplicated(KEY).any(): raise ValueError('Duplicate oracle key')
            if len(b[KEY].merge(o[KEY],on=KEY,how='inner',validate='one_to_one'))!=len(b):
                raise ValueError('Missing reference oracle')
    b['month']=b.local_date.str[:7]
    b['time_stratum']=b.local_hour//6
    if not b.time_stratum.between(0,3).all(): raise ValueError('Invalid local hour')
    return b.sort_values(KEY).reset_index(drop=True)


def sample_population(pop, *, days_per_month=10, states_per_day=4, seed=42):
    if days_per_month<1 or states_per_day<4 or seed<0:
        raise ValueError('Require >=1 day/month, >=4 states/day and nonnegative seed')
    rng=np.random.default_rng(seed)
    picks=[]
    for month,m in pop.groupby('month',sort=True):
        days=sorted(m.local_date.unique()); nd=min(days_per_month,len(days))
        selected=sorted(rng.choice(days,nd,replace=False))
        for day in selected:
            d=m[m.local_date==day]
            cells={int(h):g.sort_values(KEY) for h,g in d.groupby('time_stratum',sort=True)}
            quotas={h:1 for h in cells}
            # Allocate remaining seats to the largest remaining cells per seat.
            for _ in range(min(states_per_day,len(d))-len(cells)):
                h=max((h for h,g in cells.items() if quotas[h]<len(g)),key=lambda h:(len(cells[h])/(quotas[h]+1),-h))
                quotas[h]+=1
            for h,g in cells.items():
                n=quotas[h]; rows=g.iloc[sorted(rng.choice(len(g),n,replace=False))].copy()
                rows['month_days']=len(days); rows['sampled_month_days']=nd
                rows['cell_size']=len(g); rows['cell_sample_size']=n
                rows['inclusion_probability']=(nd/len(days))*(n/len(g))
                rows['sample_weight']=1/rows.inclusion_probability
                picks.append(rows)
    s=pd.concat(picks,ignore_index=True).sort_values(KEY).reset_index(drop=True)
    s.insert(0,'sample_id',np.arange(1,len(s)+1))
    return s


def coverage_table(pop,sample):
    """Audit marginal coverage of the design (not additional strata)."""
    frames=[]
    for name in ('month','time_stratum','source_policy','soc_pu','net_mae_kw','action_delta_kw'):
        if name in ('soc_pu','net_mae_kw'):
            cuts=np.unique(np.quantile(pop[name],[.25,.5,.75]))
            a=pd.Series(np.searchsorted(cuts,pop[name],side='left'),index=pop.index).map(lambda i:f'Q{i+1}')
            b=pd.Series(np.searchsorted(cuts,sample[name],side='left'),index=sample.index).map(lambda i:f'Q{i+1}')
            thresholds=';'.join(format(x,'.9g') for x in cuts)
        elif name=='action_delta_kw':
            a=pd.Series(np.where(pop[name]>0,'mpc_higher_signed_kw','reactive_higher_signed_kw'),index=pop.index)
            b=pd.Series(np.where(sample[name]>0,'mpc_higher_signed_kw','reactive_higher_signed_kw'),index=sample.index)
            thresholds='0'
        else:
            a=pop[name];b=sample[name];thresholds=''
        count=a.value_counts();observed=b.value_counts();weighted=sample.groupby(b).sample_weight.sum()
        for group,N in count.items():
            frames.append(dict(variable=name,group=group,population=int(N),sample=int(observed.get(group,0)),
                weighted_estimated_count=float(weighted.get(group,0)),cutpoints=thresholds))
    return pd.DataFrame(frames)
