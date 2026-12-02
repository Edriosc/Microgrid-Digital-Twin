"""Build a date-specific, isolated PLECS case from the cleaned UCSD grid."""
import argparse
import hashlib
import json
import shutil
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TZ = 'America/Los_Angeles'
TS_SIM = 15.0
DT_H = 0.25
ALPHA = 60.0
# These basenames are literal in the validated PLECS model. Their date is legacy.
LOAD_FILE = 'Load_UCSD_20180620.csv'
PV_FILE = 'PV_UCSD_20180620.csv'
BESS_FILE = 'BESS_UCSD_20180620.csv'


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def load_day(clean, day, allow_test=False):
    day = date.fromisoformat(str(day))
    if not 2015 <= day.year <= 2019:
        raise ValueError('Date outside the audited 2015–2019 grid')
    if day.year == 2019 and not allow_test:
        raise ValueError('2019 reserved for final tests; explicit --allow-test required')
    first = pd.Timestamp(day, tz=TZ).tz_convert('UTC')
    last = pd.Timestamp(day + timedelta(days=1), tz=TZ).tz_convert('UTC')
    expected = pd.date_range(first, last, freq='15min', inclusive='left')
    data = pd.read_csv(clean, usecols=['timestamp_utc', 'load_kw', 'load_kvar', 'pv_kw', 'valid', 'split'])
    data['timestamp_utc'] = pd.to_datetime(data['timestamp_utc'], utc=True, errors='raise')
    data = data.set_index('timestamp_utc')
    if not data.index.is_unique or not data.index.is_monotonic_increasing:
        raise ValueError('Cleaned input must be ordered and unique in UTC')
    selected = data.loc[(data.index >= first) & (data.index < last)].copy()
    if not selected.index.equals(expected):
        raise ValueError('Missing or off-grid UTC timestamps for requested local day')
    valid = selected.valid.astype(str).str.strip().str.lower().eq('true')
    vals = selected[['load_kw', 'load_kvar', 'pv_kw']].apply(pd.to_numeric, errors='coerce')
    bad = ~valid | ~np.isfinite(vals).all(axis=1) | (vals.load_kw < 0) | (vals.pv_kw < 0)
    if bad.any():
        raise ValueError(f'{int(bad.sum())} invalid intervals; no interpolation permitted')
    split = 'train' if day.year <= 2017 else 'validation' if day.year == 2018 else 'test'
    if not selected.split.eq(split).all():
        raise ValueError('Unexpected split labels')
    return vals, split, last


def make_case(clean, model, day, out_root, allow_test=False):
    clean, model, out_root = map(Path, (clean, model, out_root))
    day = date.fromisoformat(str(day))
    vals, split, end = load_day(clean, day, allow_test)
    # Fail safely if the canonical model changes its literal filenames.
    model_text = model.read_text(encoding='utf-8-sig')
    for name in (LOAD_FILE, PV_FILE):
        if f'"{Path(name).stem}"' not in model_text:
            raise ValueError(f'Model no longer references {name}; update exporter first')
    if 'P_BESS_ref_W' not in model_text or 'Q_BESS_ref_var' not in model_text:
        raise ValueError('Expected external BESS reference variables missing')
    n = len(vals)
    case = out_root / day.isoformat()
    # Never overwrite any existing case/results, even on repeated commands.
    case.mkdir(parents=True, exist_ok=False)
    try:
        t = np.arange(n + 1) * TS_SIM
        load = vals.load_kw.to_numpy() * 1000
        pv = vals.pv_kw.to_numpy() * 1000
        extend = lambda x: np.r_[x, x[-1]]
        pd.DataFrame({'time_s': t, 'P_ref_W': extend(load)}).to_csv(case / LOAD_FILE, index=False, float_format='%.12g')
        pd.DataFrame({'time_s': t, 'P_ref_W': extend(pv), 'Q_ref_var': 0.0}).to_csv(case / PV_FILE, index=False, float_format='%.12g')
        # Disconnected legacy source: leave a zero reference file for compatibility.
        pd.DataFrame({'time_s': t, 'P_ref_W': 0.0, 'Q_ref_var': 0.0}).to_csv(case / BESS_FILE, index=False, float_format='%.12g')
        timeline = vals.reset_index().copy()
        timeline['timestamp_local'] = vals.index.tz_convert(TZ).astype(str)
        timeline['interval_end_utc'] = (vals.index + pd.Timedelta(minutes=15)).astype(str)
        timeline['start_sim_s'] = t[:-1]
        timeline['stop_sim_s'] = t[1:]
        timeline['net_kw'] = vals.load_kw.to_numpy() - vals.pv_kw.to_numpy()
        timeline.to_csv(case / 'timeline.csv', index=False)
        shutil.copy2(model, case / 'Micro-grid.plecs')
        net = timeline.net_kw.to_numpy()
        manifest = {
            'local_date': str(day), 'timezone': TZ, 'split': split,
            'start_utc': vals.index[0].isoformat(), 'end_utc': end.isoformat(),
            'intervals': n, 'ts_sim_s': TS_SIM, 'alpha': ALPHA,
            'dt_h': DT_H, 'duration_sim_s': n * TS_SIM, 'duration_energy_h': n * DT_H,
            'model': 'Micro-grid.plecs', 'model_sha256': sha256(model),
            'clean_sha256': sha256(clean),
            'input_sha256': {p: sha256(case / p) for p in (LOAD_FILE, PV_FILE, BESS_FILE, 'timeline.csv')},
            'ideal_zero_dispatch': {
                'load_kwh': float(vals.load_kw.sum() * DT_H),
                'pv_kwh': float(vals.pv_kw.sum() * DT_H),
                'import_kwh': float(np.maximum(net, 0).sum() * DT_H),
                'export_kwh': float(np.maximum(-net, 0).sum() * DT_H),
                'peak_kw': float(max(0, net.max())),
            },
            'notes': ['CSV basenames are legacy and not the selected date.',
                      'Last row is a held endpoint, not an additional interval.',
                      'Load Q uses the plant power-factor assumption, not measured load_kvar.',
                      'PV Q=0; BESS P/Q are supplied by RPC, not the legacy CSV.',
                      'Use the manifest horizon for RPC; the copied model retains its original manual TimeSpan.',
                      'timeline.csv is plant-only future data, never pass it to a controller.'],
        }
        (case / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8')
    except BaseException:
        # Only delete the newly created directory, never a pre-existing case.
        shutil.rmtree(case)
        raise
    return case, manifest


def check_historical(case, original_dir):
    """Compare exact numerical input samples, not CSV text formatting."""
    for name in (LOAD_FILE, PV_FILE):
        a, b = pd.read_csv(Path(case)/name), pd.read_csv(Path(original_dir)/name)
        if list(a.columns) != list(b.columns) or a.shape != b.shape:
            raise ValueError(f'Historical schema mismatch: {name}')
        if not np.allclose(a.to_numpy(), b.to_numpy(), atol=1e-7, rtol=0):
            raise ValueError(f'Historical numeric mismatch: {name}')
        print(f'Historical profile OK: {name}, {len(a)} rows')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--date', required=True, help='California local date YYYY-MM-DD')
    p.add_argument('--clean', type=Path, default=ROOT/'results/eda/clean_15min.csv')
    p.add_argument('--model', type=Path, default=ROOT/'plecs/Micro-grid.plecs')
    p.add_argument('--out', type=Path, default=ROOT/'results/plecs_profiles')
    p.add_argument('--allow-test', action='store_true')
    p.add_argument('--check-historical', action='store_true', help='Only for 2018-06-20')
    args = p.parse_args()
    if args.check_historical and args.date != '2018-06-20':
        p.error('--check-historical requires 2018-06-20')
    case, manifest = make_case(args.clean, args.model, args.date, args.out, args.allow_test)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    if args.check_historical:
        check_historical(case, args.model.parent)
    print(f'CASE: {case.resolve()}')


if __name__ == '__main__':
    main()
