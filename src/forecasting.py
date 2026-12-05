"""Causal 15-minute load/PV baseline forecasters (FORECAST-01).

Index = interval START in UTC. A sample becomes available at interval END.
A forecast at issue t predicts interval starts t, t+15min, ... .
No PLECS, no weather or future actuals, no refitting on validation.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd

TZ = 'America/Los_Angeles'
STEP = pd.Timedelta(minutes=15)
MAX_HORIZON = 96
SIGNALS = ('load_kw', 'pv_kw')
METHODS = ('persistence', 'daily_persistence', 'historical_profile')


def utc_grid(index):
    idx = pd.DatetimeIndex(index)
    if idx.tz is None or idx.hasnans:
        raise ValueError('Timezone-aware timestamps required')
    idx = idx.tz_convert('UTC')
    if not (idx == idx.floor('15min')).all():
        raise ValueError('Timestamps must be on the 15-minute UTC grid')
    return idx


def issue_time(value):
    return utc_grid([pd.Timestamp(value)])[0]


def checked_history(frame):
    """Input rows may be missing or both signals NaN, never partly valid."""
    idx = utc_grid(frame.index)
    if idx.has_duplicates or not idx.is_monotonic_increasing:
        raise ValueError('History must be ordered, unique')
    values = frame[list(SIGNALS)].to_numpy(dtype=float, copy=True)
    missing = np.isnan(values).all(axis=1)
    good = np.isfinite(values).all(axis=1) & (values >= 0).all(axis=1)
    if not (good | missing).all():
        raise ValueError('Invalid history: use NaN for BOTH signals of an invalid row')
    return pd.DataFrame(values, index=idx, columns=SIGNALS)


def local_keys(index):
    local = index.tz_convert(TZ)
    weekend = np.asarray(local.dayofweek >= 5, dtype=int)
    slot = np.asarray(local.hour * 4 + local.minute // 15, dtype=int)
    return weekend, slot


@dataclass(frozen=True)
class HistoricalProfile:
    means: np.ndarray  # [weekday/weekend, slot, load/pv]
    counts: np.ndarray  # valid fitting observations per group
    fit_end_utc: pd.Timestamp  # exclusive, latest permitted fit boundary

    @classmethod
    def fit(cls, training):
        training = checked_history(training)
        years = training.index.tz_convert(TZ).year
        if not len(training) or not ((years >= 2015) & (years <= 2017)).all():
            raise ValueError('Fit requires only 2015-2017 local training data')
        x = training.to_numpy()
        valid = np.isfinite(x).all(axis=1)
        if not valid.any():
            raise ValueError('No valid training observations')
        w, s = local_keys(training.index)
        means = np.empty((2, 96, 2))
        counts = np.zeros((2, 96), dtype=int)
        # Fallback for absent group: same clock slot all days, then global mean.
        global_mean = x[valid].mean(axis=0)
        for slot in range(96):
            same_slot = valid & (s == slot)
            fallback = x[same_slot].mean(axis=0) if same_slot.any() else global_mean
            for day_type in range(2):
                mask = same_slot & (w == day_type)
                counts[day_type, slot] = int(mask.sum())
                means[day_type, slot] = x[mask].mean(axis=0) if mask.any() else fallback
        means.setflags(write=False)
        counts.setflags(write=False)
        end = pd.Timestamp('2018-01-01', tz=TZ).tz_convert('UTC')
        return cls(means, counts, end)

    def table(self):
        return pd.DataFrame([
            {'day_type': ('weekday', 'weekend')[d], 'slot': s,
             'local_clock': f'{s//4:02d}:{(s%4)*15:02d}',
             'training_count': int(self.counts[d,s]),
             'load_kw': self.means[d,s,0], 'pv_kw': self.means[d,s,1]}
            for d in range(2) for s in range(96)])

    def predict_at(self, method, origins, targets, history):
        """Vectorized causal kernel. History must have passed checked_history.

        Backtesting can pass an archive containing later rows: ONLY exact past
        timestamps computed below are ever retrieved. Public forecast() instead
        requires a strictly past-only history, for use by a controller.
        """
        if method not in METHODS:
            raise ValueError(f'Unknown method: {method}')
        origins, targets = utc_grid(origins), utc_grid(targets)
        if len(origins) != len(targets) or not len(origins):
            raise ValueError('Origins and targets must be nonempty and paired')
        if (origins < self.fit_end_utc).any():
            raise ValueError('Forecast issue precedes the frozen training cutoff')
        delta = targets - origins
        if ((delta < pd.Timedelta(0)) | (delta >= MAX_HORIZON * STEP)).any():
            raise ValueError('Targets must be within the 96-interval horizon')
        w, s = local_keys(targets)
        predictions = self.means[w, s].copy()
        fallback = np.zeros(len(origins), dtype=bool)
        if method == 'historical_profile':
            return predictions, fallback
        source = origins - STEP if method == 'persistence' else targets - MAX_HORIZON * STEP
        if not (source + STEP <= origins).all():
            raise RuntimeError('Causal source assertion failed')
        observations = history.reindex(source).to_numpy(dtype=float)
        valid = np.isfinite(observations).all(axis=1) & (observations >= 0).all(axis=1)
        predictions[valid] = observations[valid]
        fallback = ~valid
        return predictions, fallback

    def forecast(self, method, issue, history, horizon=MAX_HORIZON):
        """Controller API: accepts only realized intervals, returns future starts."""
        if isinstance(horizon, bool) or not isinstance(horizon, (int, np.integer)) or not 1 <= horizon <= MAX_HORIZON:
            raise ValueError('Horizon must be an integer in [1,96]')
        issue = issue_time(issue)
        hist = checked_history(history)
        if len(hist) and not (hist.index + STEP <= issue).all():
            raise ValueError('History contains an unfinished or future interval')
        targets = pd.date_range(issue, periods=horizon, freq=STEP)
        origins = pd.DatetimeIndex([issue] * horizon)
        values, fallback = self.predict_at(method, origins, targets, hist)
        out = pd.DataFrame(values, index=targets, columns=SIGNALS)
        out.index.name = 'target_start_utc'
        out.insert(0, 'issue_utc', issue)
        out.insert(1, 'lead_intervals', np.arange(1, horizon+1))
        out['net_kw'] = out.load_kw - out.pv_kw
        out['used_profile_fallback'] = fallback
        return out
