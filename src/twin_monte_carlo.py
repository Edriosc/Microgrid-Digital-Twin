"""DT-04: paired Bernoulli continuations on ONE virtual exogenous scenario.

No changes to the live controller, no random real action, no 2019 data.
The default score is diagnostic peak-only, not calibrated supervisor weights.
All continuations observe completed virtual intervals only.
"""
from copy import copy
from dataclasses import dataclass, asdict
from pathlib import Path
import argparse
import json
import math
import time

import numpy as np
import pandas as pd

from control_contract import ControlObservation, ControlDecision
from digital_twin import EnergyTwin, TwinState
from forecasting import STEP, SIGNALS, TZ, utc_grid, issue_time
from forecast_uncertainty import ResidualLibrary, VirtualTrajectory
from mpc_control import MPCController, HISTORY, TS_SIM, THRESHOLD
from reactive_control import decide
from twin_rollout import REACTIVE, VirtualInterval, Rollout
from twin_uncertainty import nominal_at_boundary, replay_boundary, ROOT


@dataclass(frozen=True)
class ScoreWeights:
    peak: float = 1.
    exceedance: float = 0.
    throughput: float = 0.
    deficit: float = 0.

    def __post_init__(self):
        v = tuple(asdict(self).values())
        if not all(math.isfinite(x) and x >= 0 for x in v) or not any(v):
            raise ValueError('Score weights must be finite, nonnegative and not all zero')

    def score(self, metrics, twin):
        th, cap = twin.threshold_kw, twin.model.capacity_kwh
        return (self.peak*metrics['peak_kw']/th
                + self.exceedance*metrics['exceedance_kwh']/(th*metrics['duration_h'])
                + self.throughput*metrics['throughput_kwh']/cap
                + self.deficit*metrics['terminal_deficit_kwh']/cap)


def bernoulli_sequences(n, horizon, p, seed):
    """One sequence per pair, true=MPC, false=reactive. Prefix-stable in N."""
    for value, name in ((n, 'n'), (horizon, 'horizon'), (seed, 'seed')):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            raise ValueError(f'{name} must be an integer')
    if n < 1 or horizon < 1 or seed < 0 or not math.isfinite(p) or not 0 <= p <= 1:
        raise ValueError('Invalid n, horizon, probability or seed')
    return np.random.default_rng(seed).random((n, horizon-1)) < p


def _clone(controller):
    c = copy(controller)
    c.history = controller.history.copy(deep=True)
    return c


def _advance_reactive(c, obs):
    """Consume the same completed means as MPCController.decide, without solve.

    Only for virtual copies. The first action is handled by the common snapshot.
    Keep the counter and 97-lag history current even while reactive is selected.
    """
    issue = c.start+c.k*STEP
    if c.k <= 0 or issue >= c.end or not isinstance(obs, ControlObservation):
        raise ValueError('Expected completed virtual boundary')
    if issue_time(obs.timestamp_utc) != issue or obs.time_s != c.k*TS_SIM:
        raise ValueError('Virtual observation mismatch')
    load, pv = obs.p_load_avg_kw, obs.p_pv_avg_kw
    if not np.isfinite([load,pv,obs.peak_kw]).all() or load < 0:
        raise ValueError('Invalid completed virtual measurement')
    history = c.history.copy()
    history.loc[issue-STEP, list(SIGNALS)] = [load, max(0.,pv)]
    c.history = history.iloc[-HISTORY:]
    c.k += 1


@dataclass(frozen=True)
class MonteCarloPair:
    pair_id: int
    continuation: tuple[str, ...]
    mpc: Rollout
    reactive: Rollout


@dataclass(frozen=True)
class MonteCarloEvaluation:
    pairs: tuple[MonteCarloPair, ...]
    weights: ScoreWeights
    twin: EnergyTwin
    p: float
    policy_seed: int
    mpc_solves: int
    elapsed_s: float

    def metrics_frame(self):
        return pd.DataFrame([dict(pair_id=q.pair_id, first_policy=r.policy,
            first_reference_kw=r.first_decision.p_ref_kw,
            score=self.weights.score(r.metrics,self.twin), **r.metrics)
            for q in self.pairs for r in (q.mpc,q.reactive)])

    def sequences_frame(self):
        return pd.DataFrame([dict(pair_id=q.pair_id, offset=j+1, policy=policy)
            for q in self.pairs for j,policy in enumerate(q.continuation)],
            columns=['pair_id','offset','policy'])

    def trajectories_frame(self):
        frames=[]
        for q in self.pairs:
            for r in (q.mpc,q.reactive):
                f=r.frame(); f.insert(0,'selected_policy',[r.policy,*q.continuation])
                f.insert(0,'first_policy',r.policy); f.insert(0,'pair_id',q.pair_id)
                frames.append(f)
        return pd.concat(frames,ignore_index=True)

    def paired_differences(self):
        f=self.metrics_frame()
        m=f[f.first_policy=='mpc'].set_index('pair_id')
        r=f[f.first_policy=='reactive'].set_index('pair_id')
        columns=['score','peak_kw','exceedance_kwh','throughput_kwh','loss_kwh',
                 'terminal_deficit_kwh','soc_final_pu']
        d=m[columns]-r[columns]
        return d.add_suffix('_mpc_minus_reactive').reset_index()

    def summary(self):
        f=self.metrics_frame(); d=self.paired_differences()
        rows=[]
        for key in ['score','peak_kw','exceedance_kwh','throughput_kwh','loss_kwh',
                    'terminal_deficit_kwh','soc_final_pu']:
            x=d[key+'_mpc_minus_reactive'].to_numpy(float)
            n=len(x); sd=float(np.std(x,ddof=1)) if n>1 else None
            rows.append(dict(metric=key,n=n,
                mean_mpc=float(f.loc[f.first_policy=='mpc',key].mean()),
                mean_reactive=float(f.loc[f.first_policy=='reactive',key].mean()),
                mean_difference=float(x.mean()),paired_sd=sd,
                paired_se=None if sd is None else sd/math.sqrt(n),
                positive=int((x>1e-9).sum()),negative=int((x< -1e-9).sum()),
                ties=int((np.abs(x)<=1e-9).sum())))
        return pd.DataFrame(rows)


def evaluate_monte_carlo(controller, observation, trajectory, *, n, p=.5,
                         policy_seed=42, weights=ScoreWeights(), initial_state=None,
                         recorded_first_refs=None):
    """Evaluate two first actions with N common Bernoulli continuations each.

    A single scenario is fixed. The MPC forecast is still nominal and updated
    from past virtual measurements. No first-action selection is applied here.
    Horizon may be shorter than the day's remainder for testing; the MPC
    retains its original prediction horizon. Identical actions are not pruned.
    recorded_first_refs=(MPC, reactive) is ONLY for offline replay of an
    already frozen causal decision pair. Neither reference is reoptimized.
    The normal operational API is unchanged; all later MPC solves are live.
    """
    start_time=time.perf_counter()
    nominal=nominal_at_boundary(controller,observation)
    twin=EnergyTwin(controller.bess,THRESHOLD)
    if twin.model != REACTIVE.quadratic_model():
        raise ValueError('Expected common calibrated BESS')
    if not isinstance(weights,ScoreWeights):
        raise TypeError('Expected ScoreWeights')
    if controller.k == 0:
        if initial_state is None: raise ValueError('Initial state required')
        state=twin.validate_state(initial_state)
    else:
        if initial_state is not None: raise ValueError('Use measured observation')
        if not np.isfinite([observation.p_load_kw,observation.p_pv_kw]).all() or observation.p_load_kw<0:
            raise ValueError('Invalid instantaneous observation')
        state=twin.synchronize(observation)
    if not isinstance(trajectory,pd.DataFrame) or not len(trajectory):
        raise ValueError('Expected nonempty virtual trajectory')
    idx=utc_grid(trajectory.index)
    if not idx.equals(pd.date_range(nominal.index[0],periods=len(idx),freq=STEP)) or idx[-1]+STEP>controller.end:
        raise ValueError('Invalid virtual trajectory grid or episode end')
    values=trajectory[list(SIGNALS)].to_numpy(float,copy=True)
    if not np.isfinite(values).all() or (values<0).any():
        raise ValueError('Invalid virtual powers')
    values.setflags(write=False)
    seq=bernoulli_sequences(n,len(idx),p,policy_seed)
    # Compute candidate commands once before reading the first interval.
    advanced=_clone(controller)
    if recorded_first_refs is None:
        m_action,m_audit=advanced.decide(observation)
        r_action=decide(observation,REACTIVE)
        solves=int(controller.k>0)
    else:
        if controller.k<=0 or len(recorded_first_refs)!=2:
            raise ValueError('Recorded references require a completed boundary and two commands')
        m,r=map(float,recorded_first_refs)
        r_live=decide(observation,REACTIVE)
        if not np.isfinite([m,r]).all() or abs(r-r_live.p_ref_kw)>1e-7:
            raise ValueError('Invalid recorded references / reactive mismatch')
        for u in (m,r):
            if abs(twin.model.limit_reference(u,state.soc_pu)-u)>1e-7:
                raise ValueError('Recorded reference outside feasible bounds')
        # Exactly the same completed history update as decide(), without
        # recomputing a frozen action. Nothing about the future is observed.
        _advance_reactive(advanced,observation)
        m_action=ControlDecision(m,'recorded_DT08A_mpc')
        r_action=ControlDecision(r,r_live.reason)
        m_audit=dict(mpc_issue_utc=nominal.index[0].isoformat(),mpc_horizon=len(nominal),
            mpc_history_last_utc=advanced.history.index[-1].isoformat(),
            mpc_history_valid=int(advanced.history.notna().all(axis=1).sum()),
            mpc_observed_load_avg_kw=observation.p_load_avg_kw,
            mpc_observed_pv_avg_kw=observation.p_pv_avg_kw,
            mpc_pv_floor_kw=max(0.,-observation.p_pv_avg_kw),
            mpc_forecast_load_kw=float(nominal.load_kw.iloc[0]),
            mpc_forecast_pv_kw=float(nominal.pv_kw.iloc[0]),
            mpc_forecast_net_kw=float(nominal.net_kw.iloc[0]),
            mpc_fallback_points=int(nominal.used_profile_fallback.sum()),
            mpc_solver_path='recorded_DT08A_no_solve',mpc_solver_runtime_s=0.,
            mpc_solver_iterations=0)
        solves=0
    if controller.k:
        if m_audit['mpc_horizon']!=len(nominal) or m_audit['mpc_fallback_points']!=int(nominal.used_profile_fallback.sum()):
            raise RuntimeError('MPC / twin nominal mismatch')
        for signal in ('load_kw','pv_kw','net_kw'):
            if not np.isclose(m_audit['mpc_forecast_'+signal],nominal[signal].iloc[0],atol=1e-9,rtol=0):
                raise RuntimeError('MPC / twin nominal mismatch')
    first={}
    for label,action,audit in (('mpc',m_action,m_audit),('reactive',r_action,None)):
        transition=twin.step(state,action.p_ref_kw,*values[0])
        first[label]=VirtualInterval(idx[0],action,transition,audit)

    def run(label, continuation):
        nonlocal solves
        c=_clone(advanced)
        initial=first[label]; rows=[initial]; s=initial.transition.after
        obs=initial.transition.observation((controller.k+1)*TS_SIM,(idx[0]+STEP).to_pydatetime())
        for j,policy in enumerate(continuation,1):
            if policy=='mpc':
                action,audit=c.decide(obs); solves+=1
            else:
                action,audit=decide(obs,REACTIVE),None
                _advance_reactive(c,obs)
            transition=twin.step(s,action.p_ref_kw,*values[j])
            rows.append(VirtualInterval(idx[j],action,transition,audit))
            s=transition.after
            obs=transition.observation((controller.k+j+1)*TS_SIM,(idx[j]+STEP).to_pydatetime())
        return Rollout(label,tuple(rows),twin.metrics(r.transition for r in rows))

    pairs=[]
    for i,bits in enumerate(seq):
        continuation=tuple('mpc' if b else 'reactive' for b in bits)
        pairs.append(MonteCarloPair(i+1,continuation,run('mpc',continuation),run('reactive',continuation)))
    return MonteCarloEvaluation(tuple(pairs),weights,twin,float(p),int(policy_seed),solves,time.perf_counter()-start_time)


@dataclass(frozen=True)
class UncertainMonteCarlo:
    nominal: pd.DataFrame
    virtual: VirtualTrajectory
    evaluation: MonteCarloEvaluation


def evaluate_uncertain_monte_carlo(controller, observation, library, *, scenario_seed,
                                   n, p=.5, policy_seed=42, weights=ScoreWeights(), initial_state=None):
    if not isinstance(library,ResidualLibrary): raise TypeError('Expected ResidualLibrary')
    nominal=nominal_at_boundary(controller,observation)
    virtual=library.generate_development(nominal,seed=scenario_seed,episode_start=controller.start)
    evaluation=evaluate_monte_carlo(controller,observation,virtual.frame,n=n,p=p,
        policy_seed=policy_seed,weights=weights,initial_state=initial_state)
    return UncertainMonteCarlo(nominal,virtual,evaluation)


def main():
    from mpc_control import load_controller
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--date',required=True)
    parser.add_argument('--boundary',type=int,required=True)
    parser.add_argument('--n',type=int,required=True)
    parser.add_argument('--p',type=float,default=.5)
    parser.add_argument('--scenario-seed',type=int,default=42)
    parser.add_argument('--policy-seed',type=int,default=42)
    parser.add_argument('--weights',type=float,nargs=4,default=[1.,0.,0.,0.],metavar=('PEAK','EXCESS','THROUGHPUT','DEFICIT'))
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--clean',type=Path,default=ROOT/'results/eda/clean_15min.csv')
    parser.add_argument('--forecast-report',type=Path,default=ROOT/'results/forecast/adaptive_validation/forecast_report.json')
    parser.add_argument('--residual-report',type=Path,default=ROOT/'results/forecast/residuals/residual_report.json')
    parser.add_argument('--library',type=Path,default=ROOT/'results/forecast/residuals/residual_library.npz')
    parser.add_argument('--steps',type=Path)
    a=parser.parse_args()
    if a.out.exists(): raise FileExistsError(a.out)
    weights=ScoreWeights(*a.weights)
    bernoulli_sequences(a.n,1,a.p,a.policy_seed)  # validate before data loading
    start=pd.Timestamp(a.date,tz=TZ).tz_convert('UTC')
    report=json.loads(a.forecast_report.read_text(encoding='utf-8'))
    c,meta=load_controller(start,a.clean,a.forecast_report,report['input_sha256'])
    residual=json.loads(a.residual_report.read_text(encoding='utf-8'))
    if residual['input_sha256']!=meta['clean_sha256'] or residual['forecast02_report_sha256']!=meta['forecast_report_sha256']:
        raise ValueError('Residual library provenance mismatch')
    lib=ResidualLibrary.load(a.library,a.residual_report)
    steps=a.steps or ROOT/'results/mpc/plecs_validation'/a.date/'steps.csv'
    obs=replay_boundary(c,steps,a.boundary)
    result=evaluate_uncertain_monte_carlo(c,obs,lib,scenario_seed=a.scenario_seed,n=a.n,p=a.p,
        policy_seed=a.policy_seed,weights=weights,initial_state=TwinState(.6,0.) if obs is None else None)
    e=result.evaluation; f=e.metrics_frame(); summary=e.summary()
    a.out.mkdir(parents=True,exist_ok=False)
    result.nominal.to_csv(a.out/'nominal.csv')
    result.virtual.frame.to_csv(a.out/'virtual_trajectory.csv')
    e.sequences_frame().to_csv(a.out/'sequences.csv',index=False)
    e.trajectories_frame().to_csv(a.out/'rollouts.csv',index=False)
    f.to_csv(a.out/'metrics.csv',index=False)
    e.paired_differences().to_csv(a.out/'paired_differences.csv',index=False)
    summary.to_csv(a.out/'summary.csv',index=False)
    (a.out/'metadata.json').write_text(json.dumps(dict(result.virtual.metadata,
        boundary=a.boundary,episode_start_utc=start.isoformat(),recorded_steps=str(steps) if obs else None,
        n_pairs=a.n,p_mpc=a.p,policy_seed=a.policy_seed,weights=asdict(weights),
        mpc_solves=e.mpc_solves,elapsed_rollout_s=e.elapsed_s,
        first_mpc_kw=e.pairs[0].mpc.first_decision.p_ref_kw,
        first_reactive_kw=e.pairs[0].reactive.first_decision.p_ref_kw,
        note='One shared exogenous scenario; paired SE conditional on scenario and Bernoulli policy; diagnostic weights, not calibrated supervisor.'),indent=2),encoding='utf-8')
    print(f'First MPC: {e.pairs[0].mpc.first_decision.p_ref_kw:.6f} kW; reactive: {e.pairs[0].reactive.first_decision.p_ref_kw:.6f} kW')
    print(summary.to_string(index=False))
    print(f'{a.n} pairs; {e.mpc_solves} MPC calls to solver; {e.elapsed_s:.3f} s; outputs: {a.out}')


if __name__=='__main__': main()
