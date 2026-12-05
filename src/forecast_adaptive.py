"""FORECAST-02: causal residual corrections to the two periodic baselines."""
from __future__ import annotations
from dataclasses import dataclass, replace
import numpy as np
import pandas as pd
from forecasting import (HistoricalProfile, METHODS, SIGNALS, STEP, TZ,
                         MAX_HORIZON, checked_history, issue_time, local_keys, utc_grid)

ADAPTIVE = ('historical_adaptive', 'daily_adaptive')
ALL_METHODS = METHODS + ADAPTIVE
LEADS = (1, 4, 12, 24, 48, 96)
GRID = np.linspace(0., 1., 101)


def correction_features(profile, method, origins, targets, history):
    """Base, latest residual, lead (1-based), and unavailable-source flags.

    The batch kernel may see an offline archive but only retrieves causal lags.
    history must already have passed checked_history.
    """
    if method not in ADAPTIVE:
        raise ValueError('Unknown adaptive method')
    origins, targets = utc_grid(origins), utc_grid(targets)
    base_method = 'historical_profile' if method == ADAPTIVE[0] else 'daily_persistence'
    base, base_fallback = profile.predict_at(base_method, origins, targets, history)
    latest = origins - STEP
    last = history.reindex(latest).to_numpy(dtype=float)
    if method == ADAPTIVE[0]:
        w, s = local_keys(latest)
        anchor = profile.means[w, s]
    else:
        anchor = history.reindex(latest - MAX_HORIZON * STEP).to_numpy(dtype=float)
    valid = (np.isfinite(last).all(axis=1) & np.isfinite(anchor).all(axis=1)
             & ~base_fallback)
    residual = np.zeros_like(base)
    residual[valid] = last[valid] - anchor[valid]
    lead = np.asarray((targets - origins) / STEP, dtype=int) + 1
    return base, residual, lead, ~valid


def apply_correction(base, residual, lead, lambdas):
    lam = np.asarray(lambdas, dtype=float)
    if lam.shape != (2,) or not (np.isfinite(lam).all() and ((lam >= 0) & (lam <= 1)).all()):
        raise ValueError('Require two finite lambdas in [0,1]')
    return np.maximum(0., base + residual * np.power(lam[None, :], lead[:, None]))


@dataclass(frozen=True)
class AdaptiveForecast:
    profile: HistoricalProfile
    historical_lambda: tuple[float, float]
    daily_lambda: tuple[float, float]

    def __post_init__(self):
        for v in (self.historical_lambda, self.daily_lambda):
            apply_correction(np.zeros((1,2)), np.zeros((1,2)), np.ones(1,dtype=int), v)

    def predict_at(self, method, origins, targets, history):
        if method in METHODS:
            return self.profile.predict_at(method, origins, targets, history)
        b, d, lead, fallback = correction_features(self.profile, method, origins, targets, history)
        lam = self.historical_lambda if method == ADAPTIVE[0] else self.daily_lambda
        return apply_correction(b, d, lead, lam), fallback

    def forecast(self, method, issue, history, horizon=MAX_HORIZON):
        if method in METHODS:
            return self.profile.forecast(method, issue, history, horizon)
        if isinstance(horizon, bool) or not isinstance(horizon,(int,np.integer)) or not 1 <= horizon <= MAX_HORIZON:
            raise ValueError('Horizon must be an integer in [1,96]')
        issue = issue_time(issue)
        hist = checked_history(history)
        if len(hist) and not (hist.index + STEP <= issue).all():
            raise ValueError('History contains an unfinished or future interval')
        targets = pd.date_range(issue, periods=horizon, freq=STEP)
        origins = pd.DatetimeIndex([issue]*horizon)
        values, fallback = self.predict_at(method, origins, targets, hist)
        out = pd.DataFrame(values, index=targets, columns=SIGNALS)
        out.index.name = 'target_start_utc'
        out.insert(0,'issue_utc',issue)
        out.insert(1,'lead_intervals',np.arange(1,horizon+1))
        out['net_kw'] = out.load_kw - out.pv_kw
        # For adaptive methods: true when correction unavailable or daily target lag missing.
        out['used_profile_fallback'] = fallback
        return out


def fit_adaptive(training):
    """Tune separately by signal, equal weight to 2 years x 6 leads (MSE).

    Each fold fits its profile only on earlier years. 2016 and 2017 may be
    observed sequentially in their respective backtests. Neither 2018 nor 2019
    is accepted. Once lambdas are frozen, refit periodic profile on 2015-17.
    """
    train = checked_history(training)
    years = train.index.tz_convert(TZ).year
    if set(years) != {2015,2016,2017}:
        raise ValueError('Calibration requires only 2015, 2016 and 2017')
    totals = np.zeros((len(ADAPTIVE),2,len(GRID)))
    for year in (2016,2017):
        start = pd.Timestamp(f'{year}-01-01',tz=TZ).tz_convert('UTC')
        end = pd.Timestamp(f'{year+1}-01-01',tz=TZ).tz_convert('UTC')
        # Original FORECAST-01 class has fixed 2018 cutoff. Override ONLY for
        # an internal fold whose fit explicitly excludes rows at/after start.
        profile = replace(HistoricalProfile.fit(train.loc[train.index < start]), fit_end_utc=start)
        hist = train.loc[train.index < end]
        fold = hist.loc[hist.index >= start].dropna()
        for lead in LEADS:
            targets = fold.index[fold.index >= start+(lead-1)*STEP]
            if not len(targets):
                raise ValueError(f'No calibration targets for {year}, lead {lead}')
            origins = targets-(lead-1)*STEP
            actual = fold.loc[targets,list(SIGNALS)].to_numpy()
            # Use batches of candidates to limit memory. Same target pairs for all.
            decay = GRID**lead
            for i, method in enumerate(ADAPTIVE):
                base, res, _, _ = correction_features(profile, method, origins, targets, hist)
                for s in range(2):
                    for g in range(0,len(GRID),16):
                        z = np.maximum(0.,base[:,s,None]+res[:,s,None]*decay[None,g:g+16])
                        totals[i,s,g:g+16] += np.mean((z-actual[:,s,None])**2,axis=0)
    scores = totals / (2*len(LEADS))
    rows=[]; params=[]
    for i,method in enumerate(ADAPTIVE):
        best = np.argmin(scores[i],axis=1)  # exact ties -> smaller lambda
        params.append(tuple(float(GRID[j]) for j in best))
        for s,signal in enumerate(SIGNALS):
            for j,lam in enumerate(GRID):
                rows.append(dict(method=method,signal=signal,lambda_value=float(lam),
                                 mean_fold_lead_mse_kw2=float(scores[i,s,j]), selected=bool(j==best[s])))
    return AdaptiveForecast(HistoricalProfile.fit(train),*params), pd.DataFrame(rows)
