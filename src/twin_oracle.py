"""DT-07: offline fixed-first-action peak oracle on saved DT-04/05/06 cases.

No control decision, no new scenario draw, no access to future PLECS data.
Two continuations: strict realized-PV-only, and relaxed grid charging.
Both preserve the actual candidate at offset 0, even if charging from grid.
The relaxed optimum is a lower bound on any feasible saved MC rollout.
"""
from dataclasses import dataclass
from pathlib import Path
import argparse
import json
import math

import numpy as np
import pandas as pd

from digital_twin import EnergyTwin, TwinState
from forecasting import STEP, SIGNALS, TZ, utc_grid

PEAK_TOL_KW = 1e-7
AUDIT_TOL = 1e-7  # CSV replay and certificate comparison, not a decision margin
POLICIES = ('mpc', 'reactive')
MODES = ('pv_only', 'grid_relaxed')


@dataclass(frozen=True)
class OracleResult:
    mode: str
    lower_kw: float
    upper_kw: float
    steps: tuple
    iterations: int
    first_reference_kw: float

    @property
    def peak_kw(self):
        return self.steps[-1].after.peak_kw

    def frame(self, index):
        return pd.DataFrame([dict(issue_utc=t, offset=j, load_kw=r.load_kw,
            pv_kw=r.pv_kw, bess_kw=r.bess_kw, pcc_kw=r.pcc_kw,
            soc_before=r.before.soc_pu, soc_after=r.after.soc_pu,
            peak_before_kw=r.before.peak_kw, peak_after_kw=r.after.peak_kw,
            loss_kw=r.loss_kw, grid_charge_kw=r.grid_charge_kw)
            for j,(t,r) in enumerate(zip(index,self.steps))])


def checked_trajectory(trajectory):
    if not isinstance(trajectory,pd.DataFrame) or not 1 <= len(trajectory) <= 96:
        raise ValueError('Expected 1..96 virtual intervals')
    idx=utc_grid(trajectory.index)
    if not idx.equals(pd.date_range(idx[0],periods=len(idx),freq=STEP)):
        raise ValueError('Noncontiguous trajectory')
    a=trajectory[list(SIGNALS)].to_numpy(float,copy=True)
    if not np.isfinite(a).all() or (a<0).any():
        raise ValueError('Invalid virtual powers')
    return idx,a


def solve_oracle(twin, state, trajectory, first_reference_kw, *, mode='pv_only', tol_kw=PEAK_TOL_KW):
    """Minimize the historical-inclusive peak with the first action fixed.

    Feasibility of cap z: at each subsequent step choose the smallest feasible
    signed BESS power (maximal next SOC), satisfying PCC<=z and charge rule.
    g(u)=u+a*u^2 strictly increases on the rated interval. This choice yields
    maximal reachable SOC; any feasible path with less SOC cannot permit a
    larger discharge later. By induction the greedy test is exact for this
    model (no terminal SOC equality, ramping, or minimum discharge requirement).
    Bisection gives a feasible upper bound and a lower bound within tol_kw.
    The returned schedule is one witness, not an economic optimum.
    """
    if mode not in MODES or not math.isfinite(tol_kw) or not 0<tol_kw<=1e-3:
        raise ValueError('Invalid oracle mode or tolerance')
    _,a=checked_trajectory(trajectory)
    twin.validate_state(state)
    first=twin.step(state,first_reference_kw,*a[0])
    b=twin.model

    def feasible(z):
        if first.after.peak_kw>z:
            return None
        rows=[first]; s=first.after
        for load,pv in a[1:]:
            d=load-pv
            lo,hi=b.power_bounds(s.soc_pu)
            if mode=='pv_only':
                lo=max(lo,-max(0.,-d))
            u=max(lo,d-z)
            if u>hi+1e-10:
                return None
            # Only floating-point roundoff at a feasible power bound.
            r=twin.step(s,min(hi,u),load,pv)
            if r.pcc_kw>z+1e-9:
                return None
            rows.append(r); s=r.after
        return tuple(rows)

    # Zero continuation is feasible under both charge rules.
    lo=first.after.peak_kw
    hi=max(lo,float(np.max(a[:,0]-a[:,1])))
    best=feasible(hi)
    if best is None: raise RuntimeError('Zero-continuation upper bound failed')
    at_lower=feasible(lo)
    it=0
    if at_lower is not None:
        hi=lo; best=at_lower
    else:
        while hi-lo>tol_kw:
            mid=lo+(hi-lo)/2
            trial=feasible(mid); it+=1
            if trial is None: lo=mid
            else: hi=mid; best=trial
            if it>200: raise RuntimeError('Bisection failed to converge')
    # Account for the explicit numerical feasibility allowance.
    upper=max(hi,best[-1].after.peak_kw)
    lower=max(first.after.peak_kw,lo-1e-9)
    return OracleResult(mode,lower,upper,best,it,float(first_reference_kw))


def _close(a,b,name):
    if not np.allclose(a,b,rtol=0,atol=AUDIT_TOL):
        raise ValueError(f'Saved rollout mismatch: {name}')


def analyze_case(case_dir):
    """Recompute saved trajectory metrics, then compare with oracle witnesses."""
    case=Path(case_dir)
    meta=json.loads((case/'metadata.json').read_text(encoding='utf-8'))
    if meta['sampling_mode']!='chronological_2018_development':
        raise ValueError('DT-07 permits chronological development cases only')
    issue=pd.Timestamp(meta['issue_utc']); start=pd.Timestamp(meta['episode_start_utc'])
    if issue.tzinfo is None or start.tzinfo is None or start.tz_convert(TZ).year!=2018:
        raise ValueError('Expected 2018 development episode')
    if issue!=start+int(meta['boundary'])*STEP:
        raise ValueError('Metadata boundary mismatch')
    if pd.Timestamp(meta['donor_window_end_utc'])>start:
        raise ValueError('Noncausal donor')
    traj=pd.read_csv(case/'virtual_trajectory.csv',index_col=0)
    traj.index=pd.to_datetime(traj.index,utc=True)
    idx,values=checked_trajectory(traj)
    if idx[0]!=issue or len(idx)!=meta['horizon_intervals']:
        raise ValueError('Metadata horizon mismatch')
    rows=pd.read_csv(case/'rollouts.csv')
    rows['issue_utc']=pd.to_datetime(rows.issue_utc,utc=True)
    recorded=pd.read_csv(case/'metrics.csv').set_index(['pair_id','first_policy'],verify_integrity=True)
    n=int(meta['n_pairs']); keys={(i,p) for i in range(1,n+1) for p in POLICIES}
    if n<1 or set(recorded.index)!=keys or set(rows.groupby(['pair_id','first_policy']).groups)!=keys:
        raise ValueError('Incomplete saved MC pairs')
    twin=EnergyTwin()
    state=TwinState(float(rows.soc_before.iloc[0]),float(rows.peak_before_kw.iloc[0]))
    twin.validate_state(state)
    firsts={p:float(meta['first_'+p+'_kw']) for p in POLICIES}
    audited=[]
    for i in range(1,n+1):
        seq=None
        for p in POLICIES:
            g=rows[(rows.pair_id==i)&(rows.first_policy==p)]
            if not pd.DatetimeIndex(g.issue_utc).equals(idx):
                raise ValueError('Saved interval grid mismatch')
            labels=g.selected_policy.tolist()
            if labels[0]!=p or any(x not in POLICIES for x in labels):
                raise ValueError('Invalid saved policy sequence')
            if seq is None: seq=labels[1:]
            elif seq!=labels[1:]: raise ValueError('Unpaired continuation')
            _close(g[list(SIGNALS)],values,'exogenous inputs')
            _close(g.p_ref_kw.iloc[0],firsts[p],'first command')
            s=state; transitions=[]
            for r,(load,pv) in zip(g.itertuples(),values):
                t=twin.step(s,r.p_ref_kw,load,pv)
                _close([r.soc_before,r.soc_after,r.peak_before_kw,r.peak_after_kw,r.bess_kw,r.pcc_kw,r.loss_kw],
                    [s.soc_pu,t.after.soc_pu,s.peak_kw,t.after.peak_kw,t.bess_kw,t.pcc_kw,t.loss_kw],'transition')
                transitions.append(t); s=t.after
            m=twin.metrics(transitions); orig=recorded.loc[(i,p)]
            for key,value in m.items(): _close(value,orig[key],key)
            grid_future=twin.model.dt_h*sum(r.grid_charge_kw for r in transitions[1:])
            audited.append(dict(pair_id=i,first_policy=p,mc_peak_kw=m['peak_kw'],
                mc_future_grid_charge_kwh=grid_future,pv_only_feasible=all(r.grid_charge_kw<=1e-9 for r in transitions[1:])))
    audit=pd.DataFrame(audited)
    results={}; frames=[]; certificates=[]
    for mode in MODES:
        for p in POLICIES:
            sol=solve_oracle(twin,state,traj,firsts[p],mode=mode)
            results[mode,p]=sol
            m=twin.metrics(sol.steps)
            if mode=='pv_only' and any(r.grid_charge_kw>1e-9 for r in sol.steps[1:]):
                raise RuntimeError('PV-only witness violation')
            certificates.append(dict(mode=mode,first_policy=p,first_reference_kw=firsts[p],
                peak_lower_kw=sol.lower_kw,peak_upper_kw=sol.upper_kw,
                certificate_gap_kw=sol.upper_kw-sol.lower_kw,iterations=sol.iterations,**m))
            f=sol.frame(idx); f.insert(0,'first_policy',p); f.insert(0,'mode',mode); frames.append(f)
    for mode in MODES:
        for p in POLICIES:
            sol=results[mode,p]
            mask=audit.first_policy==p
            eligible=mask if mode=='grid_relaxed' else mask&audit.pv_only_feasible
            if (audit.loc[eligible,'mc_peak_kw']<sol.lower_kw-AUDIT_TOL).any():
                raise RuntimeError('MC beats oracle lower bound: investigate model or numerical error')
        audit[mode+'_regret_kw']=[r.mc_peak_kw-results[mode,r.first_policy].peak_kw
            if mode=='grid_relaxed' or r.pv_only_feasible else np.nan for r in audit.itertuples()]
    for p in POLICIES:
        if results['grid_relaxed',p].lower_kw>results['pv_only',p].upper_kw+AUDIT_TOL:
            raise RuntimeError('Relaxed oracle worse than restricted oracle')
    pivot=audit.pivot(index='pair_id',columns='first_policy',values='mc_peak_kw')
    delta=(pivot.mpc-pivot.reactive).to_numpy()
    summary=[]
    for mode in MODES:
        m,r=results[mode,'mpc'],results[mode,'reactive']
        d=m.peak_kw-r.peak_kw
        dl,du=m.lower_kw-r.upper_kw,m.upper_kw-r.lower_kw
        comparable=audit.pv_only_feasible if mode=='pv_only' else pd.Series(True,index=audit.index)
        paired_ok=audit.assign(ok=comparable).groupby('pair_id').ok.all()
        summary.append(dict(case=case.name,issue_utc=issue.isoformat(),seed=meta['seed'],n_pairs=n,p_mpc=meta['p_mpc'],
            mode=mode,first_mpc_kw=firsts['mpc'],first_reactive_kw=firsts['reactive'],
            mc_mean_mpc_kw=float(pivot.mpc.mean()),mc_mean_reactive_kw=float(pivot.reactive.mean()),
            mc_delta_kw=float(delta.mean()),mc_paired_se_kw=float(delta.std(ddof=1)/math.sqrt(n)) if n>1 else None,
            oracle_mpc_kw=m.peak_kw,oracle_reactive_kw=r.peak_kw,oracle_delta_kw=d,
            oracle_delta_lower_kw=dl,oracle_delta_upper_kw=du,
            oracle_preference='mpc' if du < -AUDIT_TOL else 'reactive' if dl>AUDIT_TOL else 'unresolved_or_tie',
            mc_preference='mpc' if delta.mean() < -AUDIT_TOL else 'reactive' if delta.mean()>AUDIT_TOL else 'tie',
            comparable_pairs=int(paired_ok.sum()),
            mean_mpc_regret_kw=float(audit.loc[(audit.first_policy=='mpc')&audit.pair_id.isin(paired_ok[paired_ok].index),mode+'_regret_kw'].mean()),
            mean_reactive_regret_kw=float(audit.loc[(audit.first_policy=='reactive')&audit.pair_id.isin(paired_ok[paired_ok].index),mode+'_regret_kw'].mean())))
    return pd.DataFrame(summary),pd.DataFrame(certificates),pd.concat(frames,ignore_index=True),audit


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cases',type=Path,nargs='+',required=True,help='Existing DT-04/05/06 output directories')
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.out.exists(): raise FileExistsError(a.out)
    if len({c.name for c in a.cases})!=len(a.cases): raise ValueError('Duplicate case names')
    results=[]
    for c in a.cases:
        result=analyze_case(c); results.append(result)
    a.out.mkdir(parents=True,exist_ok=False)
    for c,(summary,cert,frames,audit) in zip(a.cases,results):
        dest=a.out/c.name; dest.mkdir()
        cert.to_csv(dest/'oracle_metrics.csv',index=False)
        frames.to_csv(dest/'oracle_trajectories.csv',index=False)
        audit.to_csv(dest/'mc_regret.csv',index=False)
    summary=pd.concat([r[0] for r in results],ignore_index=True)
    summary.to_csv(a.out/'summary.csv',index=False)
    print(summary[['case','mode','mc_delta_kw','oracle_delta_kw','oracle_preference','comparable_pairs']].to_string(index=False))
    print(f'Outputs: {a.out}')

if __name__=='__main__': main()
