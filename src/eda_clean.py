"""UCSD Rady Hall + SDSC PV: reproducible cleaning and training-only EDA."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

TZ = 'America/Los_Angeles'
DT = 0.25
COLS = ['load_kw', 'load_kvar', 'pv_kw', 'net_kw']


def read_meter(path, columns):
    raw = pd.read_csv(path, encoding='utf-8-sig')
    # Reverse original newest-first order BEFORE resolving repeated DST hours.
    raw = raw.iloc[::-1].copy()
    local = pd.to_datetime(raw.pop('DateTime'), format='%m/%d/%Y %H:%M', errors='raise')
    raw.index = pd.DatetimeIndex(local).tz_localize(TZ, ambiguous='infer', nonexistent='raise').tz_convert('UTC')
    if not raw.index.is_unique or not raw.index.is_monotonic_increasing:
        raise ValueError(f'Unexpected timestamp order/duplicates: {path}')
    if not (raw.index == raw.index.floor('15min')).all():
        raise ValueError(f'Off-grid timestamps: {path}')
    return raw.rename(columns=columns)[list(columns.values())].apply(pd.to_numeric, errors='raise').replace([np.inf, -np.inf], np.nan)


def run(data, out):
    out.mkdir(parents=True, exist_ok=True)
    load = read_meter(data/'BuildingLoad/RadyHall.csv', {'RealPower':'load_kw','ReactivePower':'load_kvar'})
    pv = read_meter(data/'PVGenerator/SDSC_PV.csv', {'RealPower':'pv_kw'})
    grid = pd.date_range(pd.Timestamp('2015-01-01', tz=TZ), pd.Timestamp('2020-01-01', tz=TZ), freq='15min', inclusive='left').tz_convert('UTC')
    d = load.join(pv, how='outer').reindex(grid)
    d.index.name = 'timestamp_utc'
    tiny = d.pv_kw.between(-0.001, 0, inclusive='left')
    d['pv_tiny_negative_corrected'] = tiny
    d.loc[tiny, 'pv_kw'] = 0
    bad = (d.load_kw < 0) | (d.pv_kw < 0)
    d['physical_flag'] = bad
    d['valid'] = d[['load_kw','load_kvar','pv_kw']].notna().all(axis=1) & ~bad
    d['net_kw'] = (d.load_kw-d.pv_kw).where(d.valid)
    local = d.index.tz_convert(TZ)
    d['timestamp_local'] = local.astype(str)
    d['split'] = np.select([local.year<=2017, local.year==2018], ['train','validation'], default='test')
    d.to_csv(out/'clean_15min.csv')
    d.loc[~d.valid].to_csv(out/'invalid_intervals.csv')
    day = d.groupby(local.date).valid.agg(['size','sum']).rename(columns={'size':'expected','sum':'valid'})
    day['complete'] = day.expected == day.valid
    day.to_csv(out/'daily_quality.csv', index_label='local_date')
    d.loc[d.valid,COLS].describe(percentiles=[.5,.95,.99]).T.to_csv(out/'statistics.csv')
    d.groupby('split').valid.agg(['size','sum']).to_csv(out/'split_quality.csv')
    audit = {'intervals':len(d),'valid':int(d.valid.sum()),'missing_by_column':d[COLS[:3]].isna().sum().to_dict(),'tiny_pv_corrected':int(tiny.sum()),'physical_flags':int(bad.sum()),'complete_local_days':int(day.complete.sum())}
    (out/'audit.json').write_text(json.dumps(audit,indent=2), encoding='utf-8')
    # Only training data for design decisions. Retain gaps for exact lag correlation.
    t = d[d.split=='train'].copy()
    x = t[COLS].where(t.valid, axis=0)
    lag = [1,2,4,8,12,24,48,96,192,288,672]
    pd.DataFrame({c:[x[c].autocorr(k) for k in lag] for c in ['load_kw','pv_kw','net_kw']},index=lag).to_csv(out/'autocorrelation_train.csv', index_label='lag_samples')
    tl = t.index.tz_convert(TZ)
    profiles = x.groupby([tl.dayofweek>=5,tl.hour*60+tl.minute]).mean()
    profiles.index.names = ['weekend','minute_of_day']
    profiles.to_csv(out/'daily_profiles_train.csv')
    x.groupby(tl.month).agg(['mean','max']).to_csv(out/'monthly_profiles_train.csv', index_label='month')
    complete = t.valid.groupby(tl.date).transform('all')
    a = t.loc[complete & t.valid].copy()
    dates = a.index.tz_convert(TZ).date
    net = a.net_kw
    daily = net.groupby(dates).agg(['max','mean']).rename(columns={'max':'peak_kw','mean':'mean_kw'})
    daily['export_kwh'] = (-net).clip(lower=0).groupby(dates).sum()*DT
    daily['import_kwh'] = net.clip(lower=0).groupby(dates).sum()*DT
    daily.to_csv(out/'daily_peaks_train.csv', index_label='local_date')
    daily.describe(percentiles=[.5,.9,.95,.99]).T.to_csv(out/'daily_summary_train.csv')
    # Ideal clipping with no recharge within a local day, AC-side required discharge.
    summary=[]
    for threshold in [40,50,60,70,80,90,100]:
        excess = (net-threshold).clip(lower=0)
        energy = excess.groupby(dates).sum()*DT
        power = excess.groupby(dates).max()
        # Break runs on gaps or when threshold is not exceeded; do not bridge incomplete days.
        above = excess.gt(0)
        run_id = ((above != above.shift()) | (excess.index.to_series().diff()!=pd.Timedelta(minutes=15))).cumsum()
        lengths = above[above].groupby(run_id[above]).size()*DT
        summary.append({'threshold_kw':threshold,'days_exceeding':int((energy>0).sum()),'days_total':len(energy),'power_p95_kw':power.quantile(.95),'power_max_kw':power.max(),'energy_p95_kwh':energy.quantile(.95),'energy_max_kwh':energy.max(),'event_duration_p95_h':lengths.quantile(.95),'event_duration_max_h':lengths.max()})
        pd.DataFrame({'energy_ac_kwh':energy,'power_kw':power}).to_csv(out/f'clipping_{threshold}kw_train.csv',index_label='local_date')
    s=pd.DataFrame(summary)
    s.to_csv(out/'clipping_summary_train.csv',index=False)
    fig,ax=plt.subplots(figsize=(9,4)); profiles.xs(False)[['load_kw','pv_kw','net_kw']].plot(ax=ax); ax.set(xlabel='Local time (minutes from midnight)',ylabel='kW',title='Training: mean weekday profiles'); fig.tight_layout(); fig.savefig(out/'daily_profiles_train.png',dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4)); daily.peak_kw.hist(ax=ax,bins=30); ax.set(xlabel='Daily net peak (kW)',ylabel='Days',title='Training: complete local days'); fig.tight_layout(); fig.savefig(out/'daily_peaks_train.png',dpi=150); plt.close(fig)
    print(json.dumps(audit,indent=2)); print(s.to_string(index=False))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('data/Data Files'))
    p.add_argument('--out',type=Path,default=Path('results/eda'))
    args=p.parse_args(); run(args.data,args.out)
