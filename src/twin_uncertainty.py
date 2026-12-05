"""DT-03: one chronological residual scenario and two causal virtual rollouts.

Development episodes remain restricted to 2018. No 2019 actuals, no supervisor,
no mutation of the live MPC adapter. A forecast and a virtual plant trajectory
are separate objects. Only the virtual plant receives the perturbed trajectory.
"""
from dataclasses import dataclass
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from control_contract import ControlObservation
from digital_twin import TwinState, EnergyTwin
from forecasting import SIGNALS, STEP, TZ, checked_history, issue_time
from forecast_uncertainty import ResidualLibrary, VirtualTrajectory
from mpc import horizon_until_midnight
from mpc_control import MPCController, HISTORY, HORIZON, METHOD, TS_SIM
from twin_rollout import PairedRollout, evaluate_policies

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class UncertainEvaluation:
    nominal: pd.DataFrame
    virtual: VirtualTrajectory
    rollouts: PairedRollout


def nominal_at_boundary(controller, observation):
    """Forecast from exactly the completed history used by the next MPC call.

    At midnight the forecast serves the virtual plant, not the zero first
    action of the existing controller. Copy and append only the observed mean.
    """
    if not isinstance(controller, MPCController):
        raise TypeError('Expected MPCController')
    if not isinstance(controller.k, int) or controller.k < 0:
        raise ValueError('Invalid controller counter')
    issue = controller.start + controller.k*STEP
    if issue >= controller.end:
        raise ValueError('Episode already complete')
    history = checked_history(controller.history)
    if len(history) and not (history.index+STEP <= issue).all():
        raise ValueError('Future or unfinished history')
    if controller.k == 0:
        if observation is not None:
            raise ValueError('First boundary must have no observation')
    else:
        if not isinstance(observation, ControlObservation):
            raise ValueError('Expected completed observation')
        if (issue_time(observation.timestamp_utc) != issue or
                observation.time_s != controller.k*TS_SIM):
            raise ValueError('Observation does not match current boundary')
        load, pv = observation.p_load_avg_kw, observation.p_pv_avg_kw
        if not np.isfinite([load,pv]).all() or load < 0:
            raise ValueError('Invalid completed interval measurement')
        history.loc[issue-STEP, list(SIGNALS)] = [load,max(0.,pv)]
    history = history.iloc[-HISTORY:]
    h = horizon_until_midnight(issue,HORIZON)
    nominal = controller.forecaster.forecast(METHOD,issue,history,horizon=h)
    if not nominal.index.equals(pd.date_range(issue,periods=h,freq=STEP)):
        raise ValueError('Forecast target mismatch')
    return nominal


def evaluate_uncertain_policies(controller, observation, library, *, seed, initial_state=None):
    """One shared sampled virtual trajectory; independent closed-loop policies.

    Call before the real MPC's decide(). The development donor pool is frozen
    at episode midnight. The controller and all its real history stay intact.
    """
    if not isinstance(library, ResidualLibrary):
        raise TypeError('Expected validated ResidualLibrary')
    nominal = nominal_at_boundary(controller,observation)
    if controller.k == 0:
        if initial_state is None:
            raise ValueError('Initial boundary requires TwinState')
        EnergyTwin(controller.bess).validate_state(initial_state)
    elif initial_state is not None:
        raise ValueError('Use measured state after first interval')
    virtual = library.generate_development(nominal,seed=seed,episode_start=controller.start)
    rollouts = evaluate_policies(controller,observation,virtual.frame,initial_state=initial_state)
    # Guard against divergence of the duplicated forecast input preparation.
    if controller.k:
        audit = rollouts.mpc.intervals[0].mpc_audit
        if audit['mpc_horizon'] != len(nominal) or audit['mpc_fallback_points'] != int(nominal.used_profile_fallback.sum()):
            raise RuntimeError('MPC / twin nominal forecast mismatch')
        for signal in ('load_kw','pv_kw','net_kw'):
            if not np.isclose(audit['mpc_forecast_'+signal],nominal[signal].iloc[0],rtol=0,atol=1e-9):
                raise RuntimeError('MPC / twin nominal forecast mismatch')
    return UncertainEvaluation(nominal,virtual,rollouts)


def replay_boundary(controller, steps_path, boundary):
    """Restore a boundary from the first n recorded MPC plant intervals only.

    Replay the live adapter's history updates with measured observations.
    Does not reuse the recorded MPC forecast or access later rows.
    """
    remaining = int((controller.end-controller.start)/STEP)
    if controller.k != 0 or not isinstance(boundary,int) or not 0 <= boundary < remaining:
        raise ValueError('Expected fresh controller and valid boundary')
    if not boundary:
        return None
    rows = pd.read_csv(steps_path,nrows=boundary)
    if len(rows)!=boundary:
        raise ValueError('Incomplete recorded prefix')
    obs = None
    for j,row in enumerate(rows.to_dict('records')):
        issue = controller.start+j*STEP
        if issue_time(row['mpc_issue_utc']) != issue or float(row['time_s']) != (j+1)*TS_SIM:
            raise ValueError('Recorded boundary mismatch')
        controller.decide(obs)
        obs = ControlObservation.from_sample(row['time_s'],row,controller.start.to_pydatetime(),60.)
    return obs


def main():
    from mpc_control import load_controller
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--date',required=True)
    p.add_argument('--boundary',type=int,required=True,help='Completed 15-minute intervals (64 = 16 h)')
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--clean',type=Path,default=ROOT/'results/eda/clean_15min.csv')
    p.add_argument('--forecast-report',type=Path,default=ROOT/'results/forecast/adaptive_validation/forecast_report.json')
    p.add_argument('--residual-report',type=Path,default=ROOT/'results/forecast/residuals/residual_report.json')
    p.add_argument('--library',type=Path,default=ROOT/'results/forecast/residuals/residual_library.npz')
    p.add_argument('--steps',type=Path,help='Recorded MPC steps.csv; default corresponding PLECS validation')
    a=p.parse_args()
    if a.out.exists(): raise FileExistsError(a.out)
    start=pd.Timestamp(a.date,tz=TZ).tz_convert('UTC')
    report=json.loads(a.forecast_report.read_text(encoding='utf-8'))
    controller,meta=load_controller(start,a.clean,a.forecast_report,report['input_sha256'])
    residual=json.loads(a.residual_report.read_text(encoding='utf-8'))
    if residual['input_sha256']!=meta['clean_sha256'] or residual['forecast02_report_sha256']!=meta['forecast_report_sha256']:
        raise ValueError('Residual library provenance does not match nominal predictor')
    library=ResidualLibrary.load(a.library,a.residual_report)
    steps=a.steps or ROOT/'results/mpc/plecs_validation'/a.date/'steps.csv'
    obs=replay_boundary(controller,steps,a.boundary)
    result=evaluate_uncertain_policies(controller,obs,library,seed=a.seed,
        initial_state=TwinState(.6,0.) if obs is None else None)
    a.out.mkdir(parents=True,exist_ok=False)
    result.nominal.to_csv(a.out/'nominal.csv')
    result.virtual.frame.to_csv(a.out/'virtual_trajectory.csv')
    policies=(result.rollouts.reactive,result.rollouts.mpc)
    metrics=pd.DataFrame([dict(policy=x.policy,first_reference_kw=x.first_decision.p_ref_kw,**x.metrics) for x in policies])
    for x in policies: x.frame().to_csv(a.out/(x.policy+'_rollout.csv'),index=False)
    metrics.to_csv(a.out/'metrics.csv',index=False)
    (a.out/'metadata.json').write_text(json.dumps(dict(result.virtual.metadata,
        boundary=a.boundary,episode_start_utc=start.isoformat(),recorded_steps=str(steps) if obs else None,
        note='One conditional sampled scenario; not a prediction interval or independent 2018 validation.'),indent=2),encoding='utf-8')
    print(metrics[['policy','first_reference_kw','peak_kw','exceedance_kwh','throughput_kwh','soc_final_pu']].to_string(index=False))
    print(f'Outputs: {a.out}')


if __name__=='__main__': main()
