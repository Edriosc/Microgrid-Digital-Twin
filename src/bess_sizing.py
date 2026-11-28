"""Causal, energy-only BESS screening; never uses the test split."""
import argparse
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd

DT = 0.25
TZ = 'America/Los_Angeles'
SOC_MIN, SOC_MAX, SOC_INIT = 0.20, 0.90, 0.60
ETA_C = ETA_D = 0.95


def simulate(net, capacity, power, threshold, mode):
    """Positive battery power = discharge. Continuous SOC except at missing-data gaps."""
    if capacity <= 0 or power <= 0 or mode not in ('pv_only', 'grid_headroom'):
        raise ValueError('Invalid BESS configuration')
    x = net.to_numpy(dtype=float)
    reset = np.r_[True, np.diff(net.index.asi8) != pd.Timedelta(minutes=15).value]
    e = capacity * SOC_INIT
    emin, emax = capacity * SOC_MIN, capacity * SOC_MAX
    initial, end, p, adjustment = [np.zeros(len(x)) for _ in range(4)]
    for i, demand in enumerate(x):
        if reset[i]:
            adjustment[i] = capacity * SOC_INIT - e
            e = capacity * SOC_INIT
        initial[i] = e
        if demand > threshold:
            p[i] = min(demand-threshold, power, max(0, (e-emin)*ETA_D/DT))
        else:
            available = max(0, -demand if mode == 'pv_only' else threshold-demand)
            p[i] = -min(available, power, max(0, (emax-e)/(ETA_C*DT)))
        e += DT*(ETA_C*max(-p[i],0)-max(p[i],0)/ETA_D)
        end[i] = e
    assert np.all(end >= emin-1e-8) and np.all(end <= emax+1e-8)
    assert np.all(np.abs(p) <= power+1e-8)
    delta = DT*(ETA_C*np.maximum(-p,0)-np.maximum(p,0)/ETA_D)
    np.testing.assert_allclose(end-initial, delta, atol=1e-9)
    np.testing.assert_allclose(end[-1]-capacity*SOC_INIT, delta.sum()+adjustment.sum(), atol=1e-7)
    return pd.DataFrame({'net_kw':x,'pcc_kw':x-p,'bess_kw':p,'soc_start':initial/capacity,'soc_end':end/capacity,'reset':reset,'reset_kwh':adjustment},index=net.index)


def summarize(s, threshold):
    dates = s.index.tz_convert(TZ).date
    daily = s.groupby(dates)[['net_kw','pcc_kw']].max()
    base, peak = s.net_kw.max(), s.pcc_kw.max()
    return {'days':len(daily),'days_above_limit':int((daily.pcc_kw>threshold+1e-8).sum()),'base_peak_kw':base,'peak_kw':peak,'peak_reduction_pct':100*(base-peak)/base,'daily_peak_p95_kw':daily.pcc_kw.quantile(.95),'baseline_daily_p95_kw':daily.net_kw.quantile(.95),'import_kwh':s.pcc_kw.clip(lower=0).sum()*DT,'export_kwh':(-s.pcc_kw).clip(lower=0).sum()*DT,'throughput_ac_kwh':s.bess_kw.abs().sum()*DT,'soc_final_pct':100*s.soc_end.iloc[-1],'segments':int(s.reset.sum()),'reset_net_kwh':s.reset_kwh.sum(),'reset_abs_kwh':s.reset_kwh.abs().sum()}


def run(clean, out):
    out.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(clean, parse_dates=['timestamp_utc']).set_index('timestamp_utc').sort_index()
    rows=[]
    for split in ('train','validation'):
        t=d[d.split==split]
        complete=t.valid.groupby(t.index.tz_convert(TZ).date).transform('all')
        net=t.loc[complete & t.valid,'net_kw']
        for cap,power,limit,mode in product([50,100,200],[30,50],[60,70,80,90],['pv_only','grid_headroom']):
            s=simulate(net,cap,power,limit,mode)
            rows.append(dict(split=split,capacity_kwh=cap,power_kw=power,threshold_kw=limit,mode=mode,**summarize(s,limit)))
    df=pd.DataFrame(rows)
    df.to_csv(out/'sizing_summary.csv',index=False)
    return df


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--clean',type=Path,default=Path('results/eda/clean_15min.csv'))
    p.add_argument('--out',type=Path,default=Path('results/sizing'))
    a=p.parse_args(); run(a.clean,a.out)
