"""MPC-03: causal measured-history adapter for daily RPC episodes.

Forecast inputs are completed interval means (kW), indexed by interval START.
The controller has no access to the plant timeline. Only 2018 is enabled here.
"""
from dataclasses import asdict
import json
from pathlib import Path
import numpy as np
import pandas as pd
from bess_model import BessModel
from control_contract import ControlDecision, ControlObservation
from forecasting import SIGNALS, STEP, TZ, checked_history, issue_time
from forecast_evaluation import ROOT, VALIDATION_START, VALIDATION_END, load_development, sha
from forecast_residuals import restore_model, SOURCES
from mpc import MPCWeights, horizon_until_midnight, solve_mpc

HORIZON = 96
THRESHOLD = 80.
WEIGHTS = MPCWeights(10., .1)
METHOD = 'daily_adaptive'
HISTORY = 97
TS_SIM = 15.


class MPCController:
    def __init__(self, start, history, forecast_model):
        self.start = issue_time(start)
        if not VALIDATION_START <= self.start < VALIDATION_END:
            raise ValueError('MPC-03 permits only 2018')
        local = self.start.tz_convert(TZ)
        if local != local.normalize():
            raise ValueError('Expected local midnight at episode start')
        self.end = (local + pd.DateOffset(days=1)).tz_convert('UTC')
        history = checked_history(history)
        if len(history) and not (history.index + STEP <= self.start).all():
            raise ValueError('Initial history contains unfinished or future samples')
        self.history = history.reindex(pd.date_range(self.start-HISTORY*STEP,
                                                    periods=HISTORY, freq=STEP))
        self.forecaster = forecast_model
        self.bess = BessModel()
        self.k = 0

    def decide(self, obs):
        """One call per interval. Returns (ControlDecision, scalar audit fields)."""
        issue = self.start + self.k*STEP
        if issue >= self.end:
            raise ValueError('Episode already complete')
        audit = dict(mpc_issue_utc=issue.isoformat(), mpc_horizon=0,
                     mpc_history_last_utc=self.history.index[-1].isoformat(),
                     mpc_history_valid=int(self.history.notna().all(axis=1).sum()),
                     mpc_observed_load_avg_kw=None, mpc_observed_pv_avg_kw=None,
                     mpc_pv_floor_kw=None, mpc_forecast_load_kw=None,
                     mpc_forecast_pv_kw=None, mpc_forecast_net_kw=None,
                     mpc_fallback_points=0, mpc_planned_peak_kw=None,
                     mpc_planned_final_soc=None, mpc_objective=None,
                     mpc_solver_path='not_applicable', mpc_solver_runtime_s=0.,
                     mpc_solver_iterations=0, mpc_recovery_gap=None,
                     mpc_constraint_violation=None, mpc_reference_correction_kw=0.)
        if self.k == 0:
            if obs is not None:
                raise ValueError('First action must precede any episode observation')
            self.k += 1
            return ControlDecision(0., 'initial_zero_no_observation'), audit
        if not isinstance(obs, ControlObservation):
            raise ValueError('Expected completed ControlObservation')
        if issue_time(obs.timestamp_utc) != issue or obs.time_s != self.k*TS_SIM:
            raise ValueError('Missing, duplicate or off-grid observation')
        load, pv = float(obs.p_load_avg_kw), float(obs.p_pv_avg_kw)
        if not np.isfinite([load,pv,obs.peak_kw]).all() or load < 0:
            raise ValueError('Invalid completed interval measurement')
        # A negative PV AC mean is consumption, not nonnegative PV generation.
        # Floor ONLY the forecast input; preserve raw measurements and log it.
        history = self.history.copy()
        history.loc[issue-STEP, list(SIGNALS)] = [load,max(0.,pv)]
        history = history.iloc[-HISTORY:]
        h = horizon_until_midnight(issue,HORIZON)
        f = self.forecaster.forecast(METHOD,issue,history,horizon=h)
        if not f.index.equals(pd.date_range(issue,periods=h,freq=STEP)):
            raise ValueError('Forecast target mismatch')
        result = solve_mpc(f.net_kw.to_numpy(float),obs.soc_pu,max(0.,obs.peak_kw),
                           WEIGHTS,model=self.bess,threshold_kw=THRESHOLD)
        p = self.bess.limit_reference(result.p_ref_kw,obs.soc_pu)
        correction = abs(p-result.p_ref_kw)
        if correction > 1e-5:
            raise RuntimeError('First reference outside BessModel bounds')
        audit.update(mpc_horizon=h,mpc_history_last_utc=history.index[-1].isoformat(),
            mpc_history_valid=int(history.notna().all(axis=1).sum()),
            mpc_observed_load_avg_kw=load,mpc_observed_pv_avg_kw=pv,
            mpc_pv_floor_kw=max(0.,-pv),mpc_forecast_load_kw=float(f.load_kw.iloc[0]),
            mpc_forecast_pv_kw=float(f.pv_kw.iloc[0]),mpc_forecast_net_kw=float(f.net_kw.iloc[0]),
            mpc_fallback_points=int(f.used_profile_fallback.sum()),
            mpc_planned_peak_kw=result.peak_kw,mpc_planned_final_soc=float(result.soc_pu[-1]),
            mpc_objective=result.objective,mpc_solver_path=result.solver_path,
            mpc_solver_runtime_s=result.runtime_s,mpc_solver_iterations=result.iterations,
            mpc_recovery_gap=result.recovery_gap,mpc_constraint_violation=result.max_constraint_violation,
            mpc_reference_correction_kw=correction)
        self.history = history
        self.k += 1
        return ControlDecision(p,'mpc'),audit


def load_controller(start, clean, forecast_report, clean_sha256):
    """Check provenance; expose only pre-episode history and frozen profile."""
    start = issue_time(start)
    if not VALIDATION_START <= start < VALIDATION_END:
        raise ValueError('MPC-03 permits only 2018')
    report = json.loads(Path(forecast_report).read_text(encoding='utf-8'))
    digest = sha(clean)
    if digest != clean_sha256 or digest != report['input_sha256']:
        raise ValueError('Dataset hash mismatch (case / FORECAST-02)')
    if set(report['source_sha256']) != set(SOURCES):
        raise ValueError('Unexpected FORECAST-02 source set')
    for name, expected in report['source_sha256'].items():
        if sha(Path(__file__).with_name(name)) != expected:
            raise ValueError(f'Forecast source hash mismatch: {name}')
    if report['lambdas']['daily_adaptive'] != {'load_kw':.97,'pv_kw':.91}:
        raise ValueError('Unexpected nominal predictor parameters')
    archive = load_development(clean)
    past = archive.loc[archive.index < start]
    model = restore_model(past,report)
    hist = past.loc[start-HISTORY*STEP:start-STEP,list(SIGNALS)]
    controller = MPCController(start,hist,model)
    metadata = dict(method=METHOD,max_horizon=HORIZON,threshold_kw=THRESHOLD,
        weights=asdict(WEIGHTS),bess_model=asdict(controller.bess),history_intervals=HISTORY,
        clean_sha256=digest,forecast_report_sha256=sha(forecast_report),
        forecast_report=str(Path(forecast_report).resolve()),
        history_source='pre-day dataset; then completed measured interval averages',
        negative_pv='floor to zero for predictor only; raw value retained in steps.csv',
        first_action_kw=0.,terminal_soc_constraint=None,
        source_sha256={name:sha(Path(__file__).with_name(name)) for name in
                       (*SOURCES,'mpc_control.py','mpc.py','bess_model.py','forecast_residuals.py')})
    return controller,metadata
