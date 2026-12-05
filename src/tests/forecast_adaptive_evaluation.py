"""FORECAST-02: tune on train only, compare five models on 2018."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from forecasting import STEP, TZ, SIGNALS, checked_history, utc_grid
from forecast_evaluation import (ROOT, VALIDATION_START, VALIDATION_END, load_development, sha)
from forecast_adaptive import ALL_METHODS, ADAPTIVE, LEADS, fit_adaptive

WINDOWS=(24,48,96)
THRESHOLD=80.


def ratio(a,b):
    return float(a/b) if b else None


def point_rows(method, lead, actual, pred, valid, fallback):
    y=actual[valid]; z=pred[valid]
    y=np.column_stack((y,y[:,0]-y[:,1])); z=np.column_stack((z,z[:,0]-z[:,1]))
    err=z-y; rows=[]
    for s,signal in enumerate((*SIGNALS,'net_kw')):
        cond=(y[:,s]>0 if signal=='pv_kw' else y[:,s]>=THRESHOLD if signal=='net_kw' else np.ones(len(y),dtype=bool))
        e=err[:,s]
        rows.append(dict(method=method,signal=signal,lead_intervals=lead,lead_end_minutes=lead*15,
            n=len(e),excluded_targets=int((~valid).sum()),fallback_count=int(fallback[valid].sum()),
            mae_kw=float(np.mean(np.abs(e))),rmse_kw=float(np.sqrt(np.mean(e**2))),bias_kw=float(np.mean(e)),
            conditional_n=int(cond.sum()),conditional_mae_kw=float(np.mean(np.abs(e[cond]))) if cond.any() else None,
            conditional_bias_kw=float(np.mean(e[cond])) if cond.any() else None,
            conditional_definition={'pv_kw':'actual_pv_gt_0','net_kw':'actual_net_ge_80','load_kw':'all'}[signal],
            pv_forecast_when_actual_zero_kw=float(z[y[:,s]==0,s].mean()) if signal=='pv_kw' and (y[:,s]==0).any() else None))
    return rows


def peak_row(method,H,y,z):
    e=z-y; high=y>=THRESHOLD; alarm=z>=THRESHOLD
    tp=int((high&alarm).sum()); fp=int((~high&alarm).sum()); fn=int((high&~alarm).sum())
    return dict(method=method,horizon_intervals=H,horizon_hours=H/4,n=len(y),
        peak_mae_kw=float(np.abs(e).mean()),peak_rmse_kw=float(np.sqrt(np.mean(e**2))),peak_bias_kw=float(e.mean()),
        high_peak_n=int(high.sum()),high_peak_mae_kw=float(np.abs(e[high]).mean()) if high.any() else None,
        high_peak_bias_kw=float(e[high].mean()) if high.any() else None,
        true_positive=tp,false_positive=fp,false_negative=fn,
        recall=ratio(tp,tp+fn),precision=ratio(tp,tp+fp))


def evaluate_adaptive(archive, model, start=VALIDATION_START, end=VALIDATION_END):
    """One trajectory per rolling issue; compare full window maxima, not just isolated leads."""
    start,end=utc_grid([start,end])
    if start<VALIDATION_START or end>VALIDATION_END or end-start<max(WINDOWS)*STEP:
        raise ValueError('Evaluation must be in 2018 and at least 96 intervals')
    archive=checked_history(archive)
    origins=pd.date_range(start,end-STEP,freq=STEP)
    n=len(origins); actual_peak=np.full(n,-np.inf); whole_valid=np.ones(n,dtype=bool)
    peaks={m:np.full(n,-np.inf) for m in ALL_METHODS}; rows=[]; windows=[]
    for lead in range(1,max(WINDOWS)+1):
        count=n-lead+1; issue=origins[:count]; targets=issue+(lead-1)*STEP
        actual=archive.reindex(targets).to_numpy(dtype=float); valid=np.isfinite(actual).all(axis=1)
        whole_valid[:count] &= valid
        actual_peak[:count]=np.maximum(actual_peak[:count],np.where(valid,actual[:,0]-actual[:,1],-np.inf))
        for method in ALL_METHODS:
            pred,fallback=model.predict_at(method,issue,targets,archive)
            if not np.isfinite(pred).all(): raise RuntimeError('Nonfinite prediction')
            if lead in LEADS:
                if not valid.any(): raise ValueError('No valid point targets')
                rows.extend(point_rows(method,lead,actual,pred,valid,fallback))
            peaks[method][:count]=np.maximum(peaks[method][:count],pred[:,0]-pred[:,1])
            if lead in WINDOWS:
                good=whole_valid[:count]
                if not good.any(): raise ValueError('No complete peak windows')
                w=peak_row(method,lead,actual_peak[:count][good],peaks[method][:count][good])
                w['excluded_windows']=int((~good).sum());windows.append(w)
    return pd.DataFrame(rows),pd.DataFrame(windows)


def examples(archive,model):
    rows=[]
    for day in ('2018-02-01','2018-12-05'):
        start=pd.Timestamp(day,tz=TZ).tz_convert('UTC')
        for offset in (0,24,48,72):
            issue=start+offset*STEP
            hist=archive.loc[(archive.index+STEP<=issue)&(archive.index>=issue-97*STEP)]
            for method in ALL_METHODS:
                p=model.forecast(method,issue,hist,96-offset)
                p.insert(0,'method',method); a=archive.reindex(p.index)
                for sig in SIGNALS: p['actual_'+sig]=a[sig].to_numpy()
                p['actual_net_kw']=p.actual_load_kw-p.actual_pv_kw
                rows.append(p.reset_index())
    return pd.concat(rows,ignore_index=True)


def run(clean,out):
    out=Path(out)
    if out.exists(): raise FileExistsError(out)
    archive=load_development(clean)
    train=archive.loc[archive.index<VALIDATION_START]
    validation=archive.loc[(archive.index>=VALIDATION_START)&(archive.index<VALIDATION_END)]
    model,calibration=fit_adaptive(train)
    metrics,windows=evaluate_adaptive(archive,model)
    sample=examples(archive,model)
    out.mkdir(parents=True,exist_ok=False)
    calibration.to_csv(out/'calibration.csv',index=False)
    metrics.to_csv(out/'forecast_metrics.csv',index=False)
    windows.to_csv(out/'peak_window_metrics.csv',index=False)
    sample.to_csv(out/'example_forecasts.csv',index=False)
    report=dict(training_years=[2015,2016,2017],validation_year=2018,holdout_year=2019,
        training_rows=len(train),training_valid=int(train.notna().all(axis=1).sum()),
        validation_rows=len(validation),validation_valid=int(validation.notna().all(axis=1).sum()),
        fit_end_utc=model.profile.fit_end_utc.isoformat(),timezone=TZ,
        methods=list(ALL_METHODS),leads=list(LEADS),peak_windows=list(WINDOWS),threshold_kw=THRESHOLD,
        calibration_folds=[{'profile_fit':[2015],'score_year':2016},{'profile_fit':[2015,2016],'score_year':2017}],
        calibration_objective='Per signal and method, mean MSE across 2 folds x 6 leads, equal weight; grid 0:0.01:1; tie smaller lambda.',
        lambdas={m:dict(zip(SIGNALS,lam)) for m,lam in zip(ADAPTIVE,(model.historical_lambda,model.daily_lambda))},
        input_sha256=sha(clean),source_sha256={name:sha(Path(__file__).with_name(name)) for name in ('forecasting.py','forecast_evaluation.py','forecast_adaptive.py','forecast_adaptive_evaluation.py')},
        assumptions=['Forecast at issue t sees only completed intervals. Target start t+(lead-1)*15min.',
        'Daily adaptive uses last measurement minus the measurement 24h earlier, requiring 97 past intervals for full functionality.',
        'Unavailable correction: zero correction; unavailable daily target lag: frozen historical profile without correction. Adaptive fallback_count includes both.',
        'Clip negative load/PV to zero. No upper clipping, weather data or artificial night mask; evaluate PV predictions when actual PV is zero.',
        'Peak window metrics use max of net load over the entire window at a fixed issue, common complete targets. Overlapping windows are not independent.',
        '2018 used for model comparison only, no parameter tuning; 2019 excluded. No MPC horizon or nominal predictor selected automatically.',
        'Examples include future actuals only for diagnostics; not controller input.'])
    (out/'forecast_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report['lambdas'],indent=2));print(metrics.loc[metrics.signal=='net_kw',['method','lead_intervals','mae_kw','rmse_kw','conditional_mae_kw','conditional_bias_kw']].to_string(index=False))
    print(windows.to_string(index=False));print(f'Saved {out}')
    return model,metrics,windows


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--clean',type=Path,default=ROOT/'results/eda/clean_15min.csv')
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args();run(args.clean,args.out)
