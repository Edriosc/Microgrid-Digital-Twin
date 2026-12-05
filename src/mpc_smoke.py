"""MPC-02b: synthetic and optional archived nominal forecast open-loop probes.

Not a rolling closed-loop simulation; weights and initial states illustrative.
Reads no actual_* columns, no 2019 observations, no PLECS.
"""
from __future__ import annotations
import argparse, hashlib, json, platform
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
from mpc import MPCWeights, solve_mpc, horizon_until_midnight
from bess_model import BessModel


def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()


def run(out, examples=None):
    out=Path(out)
    if out.exists(): raise FileExistsError(out)
    b=BessModel();weights=MPCWeights(1,.1)
    cases=[]
    for H in (24,48,96):
        t=np.arange(H)/H
        cases.append((f'synthetic_H{H}',None,H,50+65*np.exp(-((t-.7)/.15)**2)-65*np.exp(-((t-.25)/.1)**2),.6,0.))
    cases.extend([('known_peak',None,4,np.array([90.,110.,120.,100.]),.6,130.),
                  ('pv_recovery',None,4,np.array([-30.,-30.,110.,110.]),.201,0.),
                  ('marginal_soc',None,3,np.array([100.,120.,110.]),.20095,0.)])
    if examples is not None:
        f=pd.read_csv(examples,usecols=['method','issue_utc','target_start_utc','lead_intervals','net_kw'])
        f=f[f.method=='daily_adaptive'].copy()
        f['issue_utc']=pd.to_datetime(f.issue_utc,utc=True)
        f['target_start_utc']=pd.to_datetime(f.target_start_utc,utc=True)
        if not len(f) or not (f.issue_utc.dt.tz_convert('America/Los_Angeles').dt.year==2018).all():
            raise ValueError('Expected archived development forecasts from 2018 only')
        for issue,g in f.groupby('issue_utc'):
            g=g.sort_values('lead_intervals')
            if not np.array_equal(g.lead_intervals.to_numpy(),np.arange(1,len(g)+1)) or not np.array_equal(g.target_start_utc.to_numpy(),pd.date_range(issue,periods=len(g),freq='15min').to_numpy()):
                raise ValueError('Invalid archived trajectory grid')
            for H in (24,48,96):
                n=horizon_until_midnight(issue,H)
                if n>len(g): raise ValueError('Archived trajectory too short')
                cases.append((f'archived_{issue.isoformat()}_H{H}',issue,H,g.net_kw.to_numpy()[:n],.6,0.))
    summary=[];paths=[]
    for name,issue,H,d,s,hist in cases:
        p=solve_mpc(d,s,hist,weights,model=b)
        summary.append(dict(case=name,issue_utc=issue,configured_horizon=H,horizon=len(d),initial_soc=s,historical_peak_kw=hist,
            baseline_peak_kw=max(hist,0.,float(np.max(d))),peak_kw=p.peak_kw,p_ref_kw=p.p_ref_kw,final_soc=p.soc_pu[-1],
            min_soc=np.min(p.soc_pu),max_soc=np.max(p.soc_pu),objective=p.objective,peak_term=p.peak_term,excess_term=p.excess_term,
            effort_term=p.effort_term,loss_kwh=p.loss_kwh,throughput_kwh=p.throughput_kwh,runtime_s=p.runtime_s,iterations=p.iterations,
            max_constraint_violation=p.max_constraint_violation,max_power_roundoff_kw=p.max_power_roundoff_kw,
            effective_soc_min=p.effective_soc_min,effective_soc_max=p.effective_soc_max,solver_message=p.solver_message))
        for j in range(len(d)):
            paths.append(dict(case=name,lead=j+1,net_forecast_kw=d[j],bess_kw=p.power_kw[j],internal_kw=p.internal_kw[j],
                              pcc_kw=p.pcc_kw[j],soc_before=p.soc_pu[j],soc_after=p.soc_pu[j+1]))
    out.mkdir(parents=True,exist_ok=False)
    df=pd.DataFrame(summary);df.to_csv(out/'summary.csv',index=False);pd.DataFrame(paths).to_csv(out/'plans.csv',index=False)
    meta=dict(weights=dict(q_peak=1,q_excess=1,r_effort=.1),n_cases=len(summary),python=platform.python_version(),scipy=scipy.__version__,
              numpy=np.__version__,source_sha256={n:sha(Path(__file__).with_name(n)) for n in ['mpc.py','mpc_smoke.py','bess_model.py']},
              examples_sha256=None if examples is None else sha(examples),notes=['Weights are illustrative, not calibrated.',
              'Archived forecasts tested with synthetic SOC=.6 and historical peak=0 even at later issues, not realized plant states.',
              'Only archived nominal forecasts read; no actual columns used; no 2019 or PLECS.',
              'Open-loop probes do not measure closed-loop peak shaving performance.'])
    (out/'report.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print(df[['case','horizon','peak_kw','p_ref_kw','final_soc','runtime_s','iterations']].to_string(index=False))
    return df

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--examples',type=Path)
    args=p.parse_args();run(args.out,args.examples)
