"""CTRL-02: causal energy-only daily screening, preserving the RPC delay.

Daily episodes use the same initial SOC as PLECS. The current interval's
real load/PV are used ONLY after decide(). No terminal target or reset energy
is included in the simulated PCC: terminal imbalance is reported separately.
2019 is not selectable. This script does not call PLECS.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from dataclasses import asdict
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from bess_model import BessModel
from control_contract import ControlObservation
from reactive_control import ReactiveConfig, decide

ROOT = Path(__file__).resolve().parents[1]
TZ = 'America/Los_Angeles'
ALPHA = 60.0
TS_SIM = 15.0
DT_H = .25
SOC_INITIAL = .60
THRESHOLDS = (40., 50., 60., 70., 80., 90., 100.)
MODES = ('pv_only', 'grid_headroom')
YEARS = {'train': (2015, 2017), 'validation': (2018, 2018)}


def load_days(path, split):
    """Return complete California-local days and an explicit exclusion log."""
    if split not in YEARS:
        raise ValueError('Holdout is not permitted in screening')
    first, last = YEARS[split]
    data = pd.read_csv(path, usecols=['timestamp_utc','load_kw','pv_kw','valid','split'])
    t = pd.to_datetime(data.timestamp_utc, utc=True, errors='raise')
    local = t.dt.tz_convert(TZ)
    data = data.loc[local.dt.year.between(first, last)].copy()
    data.index = pd.DatetimeIndex(t.loc[data.index])
    if data.index.has_duplicates or not data.index.is_monotonic_increasing:
        raise ValueError('Duplicate or unordered selected timestamps')
    if not data.split.eq(split).all():
        raise ValueError('Unexpected split label in selected years')
    groups = dict(tuple(data.groupby(data.index.tz_convert(TZ).date)))
    days, excluded = [], []
    d = date(first, 1, 1)
    while d < date(last+1, 1, 1):
        start = pd.Timestamp(d, tz=TZ).tz_convert('UTC')
        end = pd.Timestamp(d+timedelta(days=1), tz=TZ).tz_convert('UTC')
        expected = pd.date_range(start, end, freq='15min', inclusive='left')
        frame = groups.get(d)
        reason = None
        if frame is None or not frame.index.equals(expected):
            reason = 'missing_or_offgrid_timestamps'
        else:
            ok = frame.valid.astype(str).str.strip().str.lower().eq('true').all()
            vals = frame[['load_kw','pv_kw']].apply(pd.to_numeric, errors='coerce').to_numpy(float)
            if not ok or not np.isfinite(vals).all() or (vals < 0).any():
                reason = 'invalid_interval'
        if reason:
            excluded.append({'local_date': str(d), 'reason': reason, 'expected_intervals': len(expected)})
        else:
            days.append((d, start.to_pydatetime(), vals))
        d += timedelta(days=1)
    if not days:
        raise ValueError(f'No complete {split} days')
    return days, excluded


def simulate_day(start_utc, values, cfg=None, model=None):
    """Return trajectory; one sample delay, ideal AC power tracking, no idle losses."""
    model = BessModel() if model is None else model
    soc = SOC_INITIAL
    obs = None
    peak = 0.
    rows = []
    for k in range(len(values)):
        # Only historical observations enter the decision. Even k=0 is zero.
        action = decide(obs, cfg) if cfg is not None else None
        p = 0. if action is None else action.p_ref_kw
        previous_soc = soc
        # Real exogenous input is realized AFTER the action is committed.
        load, pv = map(float, values[k])
        net = load-pv
        pcc = net-p
        soc = model.predict_soc(soc, p)
        if not model.soc_min-1e-10 <= soc <= model.soc_max+1e-10:
            raise RuntimeError(f'Nominal SOC violation: {soc}')
        # Roundoff at an operational boundary can occur; no clipping is needed.
        peak = max(peak, pcc, 0.)
        charge = max(-p, 0.)
        grid_charge = max(0., charge-max(-net, 0.))
        rows.append((p, pcc, soc, previous_soc, net, grid_charge, model.loss_kw(p)))
        t = (k+1)*TS_SIM
        obs = ControlObservation(t, start_utc+timedelta(seconds=t*ALPHA), soc,
                                 load, pv, pcc, p, pcc, load, pv, p, peak)
    return np.asarray(rows, dtype=float)


def daily_metrics(day, x, cfg):
    p, pcc, soc, soc_before, net, grid_charge, loss = x.T
    baseline = max(0., float(net.max()))
    peak = max(0., float(pcc.max()))
    terminal = BessModel().capacity_kwh*(soc[-1]-SOC_INITIAL)
    result = dict(local_date=str(day), intervals=len(x), duration_h=len(x)*DT_H,
                  baseline_peak_kw=baseline, peak_kw=peak, peak_reduction_kw=baseline-peak,
                  import_kwh=float(np.maximum(pcc,0).sum()*DT_H),
                  export_kwh=float(np.maximum(-pcc,0).sum()*DT_H),
                  throughput_kwh=float(np.abs(p).sum()*DT_H),
                  grid_charge_kwh=float(grid_charge.sum()*DT_H),
                  loss_kwh=float(loss.sum()*DT_H), soc_final_pu=float(soc[-1]),
                  terminal_delta_kwh=float(terminal), terminal_deficit_kwh=float(max(0.,-terminal)),
                  terminal_surplus_kwh=float(max(0.,terminal)))
    result['exceedance_kwh'] = (None if cfg is None else
                                float(np.maximum(pcc-cfg.threshold_kw,0).sum()*DT_H))
    # Exact nominal energy balance over the BESS (up to floating point).
    if abs(terminal + (p+loss).sum()*DT_H)>1e-7:
        raise RuntimeError('BESS energy balance failed')
    return result


def summarize(g):
    return dict(days=len(g), intervals=int(g.intervals.sum()),
                daily_peak_mean_kw=float(g.peak_kw.mean()),
                daily_peak_p95_kw=float(g.peak_kw.quantile(.95)),
                max_peak_kw=float(g.peak_kw.max()),
                mean_peak_reduction_kw=float(g.peak_reduction_kw.mean()),
                days_peak_worsened=int((g.peak_reduction_kw < -1e-8).sum()),
                mean_import_kwh=float(g.import_kwh.mean()), mean_export_kwh=float(g.export_kwh.mean()),
                mean_throughput_kwh=float(g.throughput_kwh.mean()),
                mean_grid_charge_kwh=float(g.grid_charge_kwh.mean()),
                mean_loss_kwh=float(g.loss_kwh.mean()),
                mean_terminal_soc_pu=float(g.soc_final_pu.mean()),
                mean_terminal_deficit_kwh=float(g.terminal_deficit_kwh.mean()),
                mean_terminal_surplus_kwh=float(g.terminal_surplus_kwh.mean()),
                mean_abs_terminal_delta_kwh=float(g.terminal_delta_kwh.abs().mean()),
                mean_exceedance_kwh=float(g.exceedance_kwh.mean()) if g.exceedance_kwh.notna().any() else None)


def pareto_flags(summary):
    # Screening aid only; no arbitrary scalar weights or automatic winner.
    obj = summary[['daily_peak_p95_kw','mean_throughput_kwh','mean_abs_terminal_delta_kwh']].to_numpy(float)
    flags = []
    for v in obj:
        dominates = (obj <= v+1e-8).all(axis=1) & (obj < v-1e-8).any(axis=1)
        flags.append(not dominates.any())
    return flags


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def run(clean, split, out, thresholds=THRESHOLDS, modes=MODES):
    if split not in YEARS:
        raise ValueError('Holdout is not permitted')
    thresholds = tuple(float(t) for t in thresholds)
    modes = tuple(modes)
    if (not thresholds or not modes or len(set(thresholds)) != len(thresholds) or
        len(set(modes)) != len(modes) or any(not math.isfinite(t) or t < 0 for t in thresholds) or
        any(m not in MODES for m in modes)):
        raise ValueError('Invalid candidate grid')
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    days, excluded = load_days(clean, split)
    out.mkdir(parents=True, exist_ok=False)
    model = BessModel()
    configs = [('baseline', None)] + [(f'{m}_{t:g}', ReactiveConfig(t,m,None,None,energy_model='quadratic')) for m in modes for t in thresholds]
    daily, summary = [], []
    for name, cfg in configs:
        entries = []
        for day, start, vals in days:
            metrics = daily_metrics(day, simulate_day(start, vals, cfg, model), cfg)
            entries.append(dict(split=split, configuration=name, mode=cfg.charge_mode if cfg else 'none',
                                threshold_kw=cfg.threshold_kw if cfg else None, **metrics))
        daily.extend(entries)
        summary.append(dict(split=split, configuration=name, mode=entries[0]['mode'],
                            threshold_kw=entries[0]['threshold_kw'], **summarize(pd.DataFrame(entries))))
        print(f'{name}: {len(entries)} days | p95 peak={summary[-1]["daily_peak_p95_kw"]:.3f} kW', flush=True)
    report = pd.DataFrame(summary)
    report['pareto_nondominated'] = pareto_flags(report)
    report.to_csv(out/'summary.csv', index=False)
    pd.DataFrame(daily).to_csv(out/'daily_metrics.csv', index=False)
    pd.DataFrame(excluded, columns=['local_date','reason','expected_intervals']).to_csv(out/'excluded_days.csv', index=False)
    meta = dict(split=split, complete_days=len(days), excluded_days=len(excluded),
                intervals=sum(len(v) for _,_,v in days), initial_soc_pu=SOC_INITIAL,
                delay_intervals=1, first_action_kw=0., dt_h=DT_H, alpha=ALPHA,
                bess_model=asdict(model), thresholds_kw=list(thresholds), modes=list(modes),
                input_sha256=sha(clean), source_sha256={name:sha(Path(__file__).with_name(name)) for name in
                    ('reactive_screening.py','reactive_control.py','bess_model.py','control_contract.py')},
                limitations=['Independent daily episodes; same initial SOC; no terminal SOC constraint.',
                             'Terminal energy imbalance reported, not a physical recharge or export.',
                             'Ideal load/PV and BESS tracking; no electrical startup or idle losses.',
                             'First decision zero, then previous interval observation only.',
                             'Pareto flag is diagnostic: p95 daily peak, throughput and absolute terminal imbalance; baseline included.',
                             'Exceedance depends on candidate threshold; not directly comparable between thresholds.'])
    (out/'screening_report.json').write_text(json.dumps(meta,indent=2), encoding='utf-8')
    print(report[['configuration','daily_peak_p95_kw','max_peak_kw','mean_peak_reduction_kw','mean_throughput_kwh','mean_terminal_soc_pu','pareto_nondominated']].to_string(index=False))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--clean', type=Path, default=ROOT/'results/eda/clean_15min.csv')
    parser.add_argument('--split', choices=tuple(YEARS), default='train')
    parser.add_argument('--thresholds', nargs='+', type=float, default=THRESHOLDS)
    parser.add_argument('--modes', nargs='+', choices=MODES, default=MODES)
    parser.add_argument('--out', type=Path, required=True)
    a = parser.parse_args()
    run(a.clean,a.split,a.out,a.thresholds,a.modes)

if __name__ == '__main__':
    main()
