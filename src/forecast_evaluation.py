"""FORECAST-01: frozen 2015-17 fit, rolling-origin validation in 2018 only."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from forecasting import HistoricalProfile, METHODS, SIGNALS, STEP, TZ, MAX_HORIZON, checked_history, utc_grid

ROOT = Path(__file__).resolve().parents[1]
LEADS = (1, 4, 12, 24, 48, 96)
VALIDATION_START = pd.Timestamp('2018-01-01', tz=TZ).tz_convert('UTC')
VALIDATION_END = pd.Timestamp('2019-01-01', tz=TZ).tz_convert('UTC')


def load_development(path):
    raw = pd.read_csv(path, usecols=['timestamp_utc', *SIGNALS, 'valid', 'split'])
    idx = pd.DatetimeIndex(pd.to_datetime(raw.timestamp_utc, utc=True, errors='raise'))
    years = idx.tz_convert(TZ).year
    keep = (years >= 2015) & (years <= 2018)
    raw = raw.loc[keep].copy()
    raw.index = utc_grid(idx[keep])
    expected = np.where(years[keep] <= 2017, 'train', 'validation')
    if not np.array_equal(raw.split.to_numpy(), expected):
        raise ValueError('Split labels disagree with local calendar years')
    vals = raw[list(SIGNALS)].apply(pd.to_numeric, errors='coerce')
    valid = raw.valid.astype(str).str.strip().str.lower().eq('true').to_numpy()
    x = vals.to_numpy(dtype=float)
    if not (np.isfinite(x[valid]).all() and (x[valid] >= 0).all()):
        raise ValueError('A row marked valid contains invalid values')
    vals.loc[~valid, :] = np.nan
    return checked_history(vals)


def evaluate(archive, profile, leads=LEADS, start=VALIDATION_START, end=VALIDATION_END):
    """Every lead uses the same target/issue pairs for all methods.

    Past validation data may be observed as time progresses, not used for fit.
    The target is used solely for scoring after prediction. Leads are numbered
    by interval END: lead 1 predicts [issue, issue+15min).
    """
    start, end = utc_grid([start,end])
    if start < VALIDATION_START or end > VALIDATION_END or start >= end:
        raise ValueError('Evaluation must lie within 2018 local time')
    archive = checked_history(archive)
    rows = []
    for lead in leads:
        if isinstance(lead, bool) or not isinstance(lead, (int,np.integer)) or not 1 <= lead <= MAX_HORIZON:
            raise ValueError('Invalid lead')
        origins = pd.date_range(start, end - lead*STEP, freq=STEP)
        if not len(origins):
            raise ValueError('Evaluation period too short')
        targets = origins + (lead-1)*STEP
        actual = archive.reindex(targets).to_numpy(dtype=float)
        valid = np.isfinite(actual).all(axis=1)
        if not valid.any():
            raise ValueError(f'No valid targets at lead {lead}')
        y = actual[valid]
        y = np.column_stack((y, y[:,0]-y[:,1]))
        for method in METHODS:
            prediction, fallback = profile.predict_at(method, origins, targets, archive)
            z = prediction[valid]
            z = np.column_stack((z, z[:,0]-z[:,1]))
            err = z-y
            for j, signal in enumerate((*SIGNALS, 'net_kw')):
                # Bias sign: forecast minus realized value.
                e = err[:,j]
                condition = y[:,j]>0 if signal=='pv_kw' else (y[:,j]>=80 if signal=='net_kw' else np.ones(len(e), dtype=bool))
                rows.append(dict(method=method, lead_intervals=int(lead), lead_end_minutes=int(lead*15),
                    signal=signal, n=int(len(e)), excluded_targets=int((~valid).sum()),
                    fallback_count=int(fallback[valid].sum()), mae_kw=float(np.abs(e).mean()),
                    rmse_kw=float(np.sqrt(np.mean(e*e))), bias_kw=float(e.mean()),
                    conditional_n=int(condition.sum()),
                    conditional_mae_kw=float(np.abs(e[condition]).mean()) if condition.any() else None,
                    conditional_definition={'pv_kw':'actual_pv_gt_0','net_kw':'actual_net_ge_80','load_kw':'all'}[signal]))
    return pd.DataFrame(rows)


def examples(archive, profile):
    """Diagnostic examples only. Future actuals never passed to forecast()."""
    rows=[]
    for day in ('2018-02-01','2018-12-05'):
        issue=pd.Timestamp(day,tz=TZ).tz_convert('UTC')
        hist=archive.loc[(archive.index+STEP<=issue) & (archive.index>=issue-96*STEP)]
        for method in METHODS:
            p=profile.forecast(method,issue,hist)
            p.insert(0,'method',method)
            a=archive.reindex(p.index)
            for sig in SIGNALS:
                p['actual_'+sig]=a[sig].to_numpy()
            p['actual_net_kw']=p.actual_load_kw-p.actual_pv_kw
            rows.append(p.reset_index())
    return pd.concat(rows,ignore_index=True)


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def run(clean,out):
    out=Path(out)
    if out.exists():
        raise FileExistsError(out)
    archive=load_development(clean)
    train=archive.loc[archive.index<VALIDATION_START]
    validation=archive.loc[(archive.index>=VALIDATION_START)&(archive.index<VALIDATION_END)]
    profile=HistoricalProfile.fit(train)
    metrics=evaluate(archive,profile)
    sample=examples(archive,profile)
    out.mkdir(parents=True,exist_ok=False)
    metrics.to_csv(out/'forecast_metrics.csv',index=False)
    profile.table().to_csv(out/'historical_profile.csv',index=False)
    sample.to_csv(out/'example_forecasts.csv',index=False)
    meta=dict(training_years=[2015,2016,2017],validation_year=2018,holdout_year=2019,
        training_rows=len(train),training_valid=int(train.notna().all(axis=1).sum()),
        validation_rows=len(validation),validation_valid=int(validation.notna().all(axis=1).sum()),
        fit_end_utc=profile.fit_end_utc.isoformat(), timezone=TZ, dt_h=.25,
        max_horizon_intervals=MAX_HORIZON,leads_intervals=list(LEADS),methods=list(METHODS),
        input_sha256=sha(clean),source_sha256={n:sha(Path(__file__).with_name(n)) for n in ('forecasting.py','forecast_evaluation.py')},
        assumptions=['Timestamp denotes interval start; observation available at interval end.',
        'Lead 1 predicts the interval starting at issue time, ending 15 minutes later.',
        'Frozen profile fit uses only valid 2015-2017 data; validation past measurements are available as they arrive.',
        'Daily persistence uses exact 24-hour UTC lag; local clock can shift at DST.',
        'Missing/invalid lag falls back to the frozen historical profile; no interpolation.',
        'Historical profile uses weekday/weekend and local 15-minute slot; empty group falls back to same slot pooled, then global mean.',
        '2019 values excluded before fitting/scoring; file hash is provenance only.',
        'No weather input, no seasonal profile beyond time of day/day type, no PV night mask.',
        'All methods use identical valid targets at each lead; different leads have different target sets.',
        'Examples include actuals for offline diagnostics only; never use example_forecasts.csv as a controller input.',
        'Runtime PLECS observation/history adapter and final model choice are pending.'])
    (out/'forecast_report.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print(metrics[['method','signal','lead_end_minutes','n','mae_kw','rmse_kw','bias_kw','fallback_count']].to_string(index=False))
    print(f'\nSaved {out}')
    return metrics


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--clean',type=Path,default=ROOT/'results/eda/clean_15min.csv')
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    run(args.clean,args.out)
