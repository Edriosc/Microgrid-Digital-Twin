"""FORECAST-03: offline joint forecast-error characterization on 2018 only.

Errors = realized minus nominal forecast. Rows are fixed-issue trajectories;
columns are 1..96 leads. No future realized data is exposed to forecast().
The residual library is for later use on the reserved 2019 period, not for
retrospective claims of out-of-sample performance in 2018.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from forecasting import HistoricalProfile, SIGNALS, STEP, TZ, MAX_HORIZON, checked_history, utc_grid
from forecast_evaluation import ROOT, VALIDATION_START, VALIDATION_END, load_development, sha
from forecast_adaptive import AdaptiveForecast

METHOD = 'daily_adaptive'
NAMES = (*SIGNALS, 'net_kw')
WINDOWS = (24, 48, 96)
ANCHORS = (1, 4, 12, 24, 48, 96)
LAGS = (1, 4, 12, 24, 48, 96)
SOURCES = ('forecasting.py', 'forecast_evaluation.py', 'forecast_adaptive.py', 'forecast_adaptive_evaluation.py')


def restore_model(archive, report):
    if report['training_years'] != [2015,2016,2017] or report['validation_year'] != 2018 or report['holdout_year'] != 2019:
        raise ValueError('Unexpected FORECAST-02 split')
    if report['fit_end_utc'] != VALIDATION_START.isoformat() or report['timezone'] != TZ:
        raise ValueError('Unexpected FORECAST-02 cutoff or timezone')
    params = report['lambdas']
    return AdaptiveForecast(HistoricalProfile.fit(archive.loc[archive.index < VALIDATION_START]),
                            tuple(params['historical_adaptive'][s] for s in SIGNALS),
                            tuple(params['daily_adaptive'][s] for s in SIGNALS))


def trajectories(archive, model, start=VALIDATION_START, end=VALIDATION_END, horizon=MAX_HORIZON):
    """Batch causal predictions and separate realized targets. Complete windows only."""
    start, end = utc_grid([start,end])
    if start < VALIDATION_START or end > VALIDATION_END or not 1 <= horizon <= MAX_HORIZON or end-start < horizon*STEP:
        raise ValueError('Invalid validation period or horizon')
    archive = checked_history(archive)
    origins = pd.date_range(start, end-horizon*STEP, freq=STEP)
    forecast = np.empty((len(origins), horizon, 2)); actual = np.empty_like(forecast)
    fallback = np.zeros((len(origins), horizon), dtype=bool)
    for j in range(horizon):
        targets = origins+j*STEP
        forecast[:,j], fallback[:,j] = model.predict_at(METHOD, origins, targets, archive)
        actual[:,j] = archive.reindex(targets).to_numpy(dtype=float)
    if not np.isfinite(forecast).all(): raise ValueError('Nonfinite nominal forecasts')
    valid = np.isfinite(actual).all(axis=(1,2))
    if not valid.any(): raise ValueError('No complete realized windows')
    return origins[valid], forecast[valid], actual[valid], fallback[valid], int((~valid).sum())


def with_net(x):
    return np.concatenate((x, (x[...,0]-x[...,1])[...,None]), axis=-1)


def stats(x):
    x = np.asarray(x, dtype=float)
    if not len(x): return dict(n=0, bias_kw=None, std_kw=None, mae_kw=None, rmse_kw=None, q05_kw=None, q50_kw=None, q95_kw=None)
    q = np.quantile(x, [.05,.5,.95])
    return dict(n=len(x), bias_kw=float(x.mean()), std_kw=float(x.std()), mae_kw=float(np.abs(x).mean()),
                rmse_kw=float(np.sqrt(np.mean(x*x))), q05_kw=float(q[0]), q50_kw=float(q[1]), q95_kw=float(q[2]))


def corr(a,b):
    a,b=np.asarray(a),np.asarray(b)
    if len(a)<2 or a.std()==0 or b.std()==0: return None
    return float(np.corrcoef(a,b)[0,1])


def characterize(origins, forecast, actual):
    """Summaries distinguish observable conditioning from retrospective diagnostics."""
    f,y=with_net(forecast),with_net(actual)
    e=y-f; H=e.shape[1]; leads=[]; groups=[]; cross=[]; temporal=[]; peaks=[]
    local=origins.tz_convert(TZ)
    for j in range(H):
        for s,name in enumerate(NAMES):
            leads.append(dict(lead=j+1, signal=name, **stats(e[:,j,s])))
            if j+1 in ANCHORS:
                # Only nominal forecasts and local issue time are observable at issue.
                for h in (0,6,12,18):
                    mask=(local.hour>=h)&(local.hour<h+6)
                    groups.append(dict(lead=j+1,signal=name,condition='issue_local_hour',group=f'{h:02d}-{h+6:02d}',**stats(e[mask,j,s])))
                for condition, v in [('forecast_net_ge_80',f[:,j,2]>=80),('actual_net_ge_80_diagnostic_only',y[:,j,2]>=80),('forecast_pv_positive',f[:,j,1]>0)]:
                    for flag in (False,True):
                        groups.append(dict(lead=j+1,signal=name,condition=condition,group=str(flag),**stats(e[v==flag,j,s])))
        cross.append(dict(lead=j+1,n=len(e),load_pv_corr=corr(e[:,j,0],e[:,j,1]),load_net_corr=corr(e[:,j,0],e[:,j,2]),pv_net_corr=corr(e[:,j,1],e[:,j,2])))
    for j in (a-1 for a in ANCHORS if a<=H):
        for lag in LAGS:
            if j+lag<H:
                for s,name in enumerate(NAMES):
                    temporal.append(dict(kind='within_issue',lead=j+1,lag_intervals=lag,signal=name,n=len(e),correlation=corr(e[:,j,s],e[:,j+lag,s])))
            # Same lead, different issues at exact UTC separation (never join across gaps).
            other=origins.get_indexer(origins+lag*STEP); mask=other>=0
            for s,name in enumerate(NAMES):
                temporal.append(dict(kind='across_issues',lead=j+1,lag_intervals=lag,signal=name,n=int(mask.sum()),correlation=corr(e[mask,j,s],e[other[mask],j,s])))
    for h in (v for v in WINDOWS if v<=H):
        fp=f[:,:h,2].max(axis=1); yp=y[:,:h,2].max(axis=1); err=yp-fp
        for name,mask in [('all',np.ones(len(e),dtype=bool)),('forecast_peak_ge_80',fp>=80),('forecast_peak_lt_80',fp<80),('actual_peak_ge_80_diagnostic_only',yp>=80)]:
            peaks.append(dict(horizon_intervals=h,condition=name,**stats(err[mask])))
    return tuple(pd.DataFrame(x) for x in (leads,groups,cross,temporal,peaks))


def run(clean, report_path, out, save_library=False):
    clean,report_path,out=map(Path,(clean,report_path,out))
    if out.exists(): raise FileExistsError(out)
    report=json.loads(report_path.read_text(encoding='utf-8'))
    if sha(clean)!=report['input_sha256']: raise ValueError('Dataset differs from FORECAST-02')
    for name in SOURCES:
        if sha(Path(__file__).with_name(name))!=report['source_sha256'][name]:
            raise ValueError(f'Source differs from FORECAST-02: {name}')
    archive=load_development(clean)
    model=restore_model(archive,report)
    origins,f,y,fb,excluded=trajectories(archive,model)
    tables=characterize(origins,f,y)
    out.mkdir(parents=True,exist_ok=False)
    for name,table in zip(('lead_metrics','conditional_metrics','cross_signal_correlation','temporal_correlation','peak_error_metrics'),tables):
        table.to_csv(out/(name+'.csv'),index=False)
    if save_library:
        # Preserve joint errors AND nominal values; no need to save actuals twice.
        np.savez_compressed(out/'residual_library.npz',issue_utc_ns=origins.as_unit('ns').asi8,
                            nominal_kw=f, errors_kw=y-f, fallback=fb)
    meta=dict(method=METHOD,lambdas=report['lambdas'][METHOD],error_sign='actual_minus_forecast',
              calibration_year=2018,holdout_year=2019,fit_years=report['training_years'],timezone=TZ,
              horizon_intervals=MAX_HORIZON,interval_minutes=15,signals=list(SIGNALS),
              n_complete_windows=len(origins),excluded_windows=excluded,fallback_points=int(fb.sum()),
              first_issue_utc=origins[0].isoformat(),last_issue_utc=origins[-1].isoformat(),
              input_sha256=sha(clean),forecast02_report_sha256=sha(report_path),
              source_sha256={name:sha(Path(__file__).with_name(name)) for name in (*SOURCES,Path(__file__).name)},
              residual_library_saved=bool(save_library),
              notes=['All lead summaries use the same complete 96-lead windows, unlike FORECAST-02 point metrics.',
                     'Positive error means nominal underprediction. Net error = load error minus PV error.',
                     'Conditional statistics using actual values are offline diagnostics only, never sampling criteria at issue.',
                     'Within-issue correlation compares different leads from one forecast; across-issues correlation compares one lead at distinct issues.',
                     'Overlapping windows are dependent. No uncertainty model or perturbation rule has been fitted yet.',
                     'Library based on 2018 is available for later 2019 evaluation; not valid for as-if-live 2018 uncertainty calibration.',
                     'NPZ timestamps are UTC nanoseconds since Unix epoch; arrays are [issue, lead, signal] for nominal/errors and [issue, lead] for fallback.'])
    (out/'residual_report.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print(tables[0].query('lead in @ANCHORS').to_string(index=False))
    print(f'\nSaved {out}; {len(origins)} complete windows')
    return tables


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--clean',type=Path,default=ROOT/'results/eda/clean_15min.csv')
    p.add_argument('--report',type=Path,default=ROOT/'results/forecast/adaptive_validation/forecast_report.json')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--save-library',action='store_true')
    args=p.parse_args(); run(args.clean,args.report,args.out,args.save_library)
