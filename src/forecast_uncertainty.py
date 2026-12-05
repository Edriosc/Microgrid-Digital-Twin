"""FORECAST-04: one causal empirical residual trajectory per issue.
No future actuals enter the sampling interface. Calibration library: 2018 only.
"""
from __future__ import annotations
import argparse, hashlib, json
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TZ = 'America/Los_Angeles'
STEP = pd.Timedelta(minutes=15)
SIGNALS = ('load_kw', 'pv_kw')
PV_MAX_KW = 65.31
THRESHOLD_KW = 80.0


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def slot(idx):
    local = idx.tz_convert(TZ)
    return np.asarray(local.hour * 4 + local.minute // 15)


def checked_time(value):
    t = pd.Timestamp(value)
    if pd.isna(t) or t.tz is None:
        raise ValueError('Timezone-aware issue required')
    t = t.tz_convert('UTC')
    if t != t.floor('15min'):
        raise ValueError('Issue must lie on 15-minute grid')
    return t


@dataclass(frozen=True)
class VirtualTrajectory:
    frame: pd.DataFrame
    metadata: dict


class ResidualLibrary:
    def __init__(self, issues, nominal, errors, fallback, report, provenance=None):
        self.issues = pd.DatetimeIndex(issues)
        if self.issues.tz is None or self.issues.hasnans:
            raise ValueError('Invalid issue timestamps')
        self.issues = self.issues.tz_convert('UTC')
        if (not len(self.issues) or self.issues.has_duplicates or not self.issues.is_monotonic_increasing
                or not (self.issues == self.issues.floor('15min')).all()):
            raise ValueError('Issues must be unique, ordered, on grid')
        if (report.get('method') != 'daily_adaptive' or report.get('error_sign') != 'actual_minus_forecast'
                or report.get('calibration_year') != 2018 or report.get('holdout_year') != 2019
                or report.get('fit_years') != [2015,2016,2017] or report.get('timezone') != TZ
                or report.get('signals') != list(SIGNALS) or report.get('horizon_intervals') != 96
                or report.get('interval_minutes') != 15 or report.get('residual_library_saved') is not True
                or report.get('lambdas') != {'load_kw':.97,'pv_kw':.91}):
            raise ValueError('Incompatible FORECAST-03 report')
        self.cutoff = pd.Timestamp('2019-01-01',tz=TZ).tz_convert('UTC')
        if not ((self.issues.tz_convert(TZ).year == 2018).all() and (self.issues+96*STEP<=self.cutoff).all()):
            raise ValueError('Library must contain completed 2018 windows only')
        self.nominal = np.array(nominal,dtype=float,copy=True)
        self.errors = np.array(errors,dtype=float,copy=True)
        fb = np.asarray(fallback)
        shape=(len(self.issues),96,2)
        if self.nominal.shape != shape or self.errors.shape != shape or fb.shape != shape[:2] or fb.dtype.kind!='b':
            raise ValueError('Unexpected NPZ shapes or fallback dtype')
        if (not np.isfinite(self.nominal).all() or not np.isfinite(self.errors).all()
                or (self.nominal<0).any() or (self.nominal+self.errors < -1e-9).any()):
            raise ValueError('Invalid power/error arrays')
        if (report.get('n_complete_windows') != len(self.issues) or report.get('fallback_points') != int(fb.sum())
                or checked_time(report['first_issue_utc']) != self.issues[0]
                or checked_time(report['last_issue_utc']) != self.issues[-1]):
            raise ValueError('Library/report mismatch')
        # Calibration had no fallback; exclude any incomplete-information donor.
        self.eligible=~fb.any(axis=1)
        if not self.eligible.any(): raise ValueError('No eligible donors')
        self.slots=slot(self.issues)
        self.peak_prefix=np.maximum.accumulate(self.nominal[:,:,0]-self.nominal[:,:,1],axis=1)
        for a in (self.nominal,self.errors,self.eligible,self.slots,self.peak_prefix): a.setflags(write=False)
        self.provenance=dict(provenance or {})

    @classmethod
    def load(cls, library_path, report_path):
        library_path,report_path=Path(library_path),Path(report_path)
        report=json.loads(report_path.read_text(encoding='utf-8'))
        with np.load(library_path,allow_pickle=False) as z:
            ns=z['issue_utc_ns']
            if ns.ndim!=1 or ns.dtype.kind!='i': raise ValueError('Expected UTC nanoseconds')
            return cls(pd.to_datetime(ns,unit='ns',utc=True),z['nominal_kw'],z['errors_kw'],z['fallback'],report,
                       {'library_sha256':sha(library_path),'report_sha256':sha(report_path),'input_sha256':report.get('input_sha256')})

    def pool(self, issue_slot, horizon, high):
        """Exact local slot and predicted peak class; explicit fallback."""
        return self._pool(issue_slot, horizon, high, self.eligible)

    def _pool(self, issue_slot, horizon, high, eligible):
        same=eligible & (self.slots==issue_slot)
        regime=(self.peak_prefix[:,horizon-1]>=THRESHOLD_KW)==high
        for mask,label in ((same&regime,'slot_and_peak'),(same,'slot_only'),
                           (eligible & (self.slots//24==issue_slot//24) & regime,'six_hour_and_peak'),
                           (eligible & (self.slots//24==issue_slot//24),'six_hour_only'),
                           (eligible,'global')):
            ids=np.flatnonzero(mask)
            if len(ids): return ids,label
        raise RuntimeError('No donors')

    def generate(self, nominal, *, seed):
        """Nominal = public forecast() output, one issue, 1..96 future starts.
        Same issue, horizon, seed and input -> identical donor. Do not call
        separately per policy; pass this same realization to both rollouts.
        """
        return self._generate(nominal, seed=seed, eligible=self.eligible)

    def generate_development(self, nominal, *, seed, episode_start):
        """2018 development only: freeze donors to full windows ended by midnight.

        The full library is validated as before; only the chronological prefix
        is eligible. Never fall back to later donors if that prefix is empty.
        The predictor weights were selected on 2018, so this is development,
        not independent out-of-sample validation.
        """
        start=checked_time(episode_start)
        local=start.tz_convert(TZ)
        if local.year!=2018 or local!=local.normalize():
            raise ValueError('Expected 2018 local midnight for development')
        end=(local+pd.DateOffset(days=1)).tz_convert('UTC')
        if not len(nominal): raise ValueError('Empty nominal forecast')
        issue=checked_time(nominal['issue_utc'].iloc[0])
        if not start<=issue<end or issue+len(nominal)*STEP>end:
            raise ValueError('Development forecast outside episode')
        eligible=self.eligible & (self.issues+96*STEP<=start)
        if not eligible.any():
            raise ValueError('No completed pre-episode residual windows')
        result=self._generate(nominal,seed=seed,eligible=eligible,development_start=start)
        return VirtualTrajectory(result.frame, dict(result.metadata,
            sampling_mode='chronological_2018_development',
            donor_cutoff_utc=start.isoformat(), eligible_donors=int(eligible.sum()),
            donor_window_end_utc=(self.issues[result.metadata['donor_index']]+96*STEP).isoformat()))

    def _generate(self, nominal, *, seed, eligible, development_start=None):
        if isinstance(seed,bool) or not isinstance(seed,(int,np.integer)) or seed<0:
            raise ValueError('Seed must be a nonnegative integer')
        h=len(nominal)
        if not 1<=h<=96: raise ValueError('Horizon must be 1..96')
        issue=checked_time(nominal['issue_utc'].iloc[0])
        if development_start is None and issue<self.cutoff:
            raise ValueError('2018 library not available before 2019')
        if not all(checked_time(t)==issue for t in nominal['issue_utc']): raise ValueError('Mixed issues')
        idx=pd.DatetimeIndex(nominal.index)
        expected=pd.date_range(issue,periods=h,freq=STEP)
        if idx.tz is None or not idx.tz_convert('UTC').equals(expected): raise ValueError('Invalid target grid')
        if not np.array_equal(nominal['lead_intervals'].to_numpy(),np.arange(1,h+1)): raise ValueError('Invalid leads')
        v=nominal[list(SIGNALS)].to_numpy(dtype=float)
        if not np.isfinite(v).all() or (v<0).any(): raise ValueError('Invalid nominal power')
        net=v[:,0]-v[:,1]
        if 'net_kw' in nominal and not np.allclose(nominal.net_kw,net,rtol=0,atol=1e-9): raise ValueError('Invalid net forecast')
        high=bool(net.max()>=THRESHOLD_KW)
        ids,level=self._pool(int(slot(pd.DatetimeIndex([issue]))[0]),h,high,eligible)
        # Stable per-issue draw; no mutable global RNG or policy-dependent seed.
        key=hashlib.sha256(f'{int(seed)}|{issue.isoformat()}|{h}'.encode()).digest()
        rng=np.random.default_rng(int.from_bytes(key[:16],'little'))
        donor=int(rng.choice(ids))
        e=self.errors[donor,:h].copy(); raw=v+e
        virt=np.maximum(raw,0.); virt[:,1]=np.minimum(virt[:,1],PV_MAX_KW)
        applied=virt-v
        out=pd.DataFrame({'issue_utc':issue,'lead_intervals':np.arange(1,h+1),
            'nominal_load_kw':v[:,0],'nominal_pv_kw':v[:,1],'nominal_net_kw':net,
            'sampled_load_error_kw':e[:,0],'sampled_pv_error_kw':e[:,1],
            'load_kw':virt[:,0],'pv_kw':virt[:,1],'net_kw':virt[:,0]-virt[:,1],
            'applied_load_error_kw':applied[:,0],'applied_pv_error_kw':applied[:,1]},index=expected)
        out.index.name='target_start_utc'
        meta=dict(issue_utc=issue.isoformat(),horizon_intervals=h,seed=int(seed),donor_index=donor,
                  donor_issue_utc=self.issues[donor].isoformat(),pool_size=len(ids),pool_level=level,
                  forecast_peak_kw=float(net.max()),forecast_peak_ge_80=high,
                  load_lower_clips=int((raw[:,0]<0).sum()),pv_lower_clips=int((raw[:,1]<0).sum()),
                  pv_upper_clips=int((raw[:,1]>PV_MAX_KW).sum()),
                  positive_virtual_pv_at_zero_nominal=int(((v[:,1]==0)&(virt[:,1]>0)).sum()),**self.provenance)
        return VirtualTrajectory(out,meta)


def audit(library, out, seed):
    """Pool support and synthetic smoke probes only; never reads 2019 actuals."""
    out=Path(out)
    if out.exists(): raise FileExistsError(out)
    rows=[]
    for h in (24,48,96):
        for s in range(96):
            for high in (False,True):
                ids,level=library.pool(s,h,high)
                rows.append(dict(horizon_intervals=h,local_slot=s,forecast_peak_ge_80=high,pool_size=len(ids),pool_level=level))
    probes=[]; frames=[]
    for h in (24,48,96):
        for hour in (0,6,12,18):
            for high in (False,True):
                issue=pd.Timestamp('2019-01-01',tz=TZ)+pd.Timedelta(hours=hour)
                idx=pd.date_range(issue.tz_convert('UTC'),periods=h,freq=STEP)
                local=idx.tz_convert(TZ); clock=np.asarray(local.hour+local.minute/60)
                pv=np.maximum(0,30*np.sin(np.pi*(clock-6)/12)); load=np.full(h,100. if high else 55.)
                frame=pd.DataFrame({'issue_utc':idx[0],'lead_intervals':np.arange(1,h+1),'load_kw':load,'pv_kw':pv},index=idx)
                result=library.generate(frame,seed=seed)
                again=library.generate(frame,seed=seed)
                if not result.frame.equals(again.frame) or result.metadata!=again.metadata: raise RuntimeError('Nonreproducible')
                probe_id=f'{h}_{hour}_{int(high)}'; probes.append({'probe_id':probe_id,**result.metadata})
                f=result.frame.copy();f.insert(0,'probe_id',probe_id);frames.append(f.reset_index())
    out.mkdir(parents=True,exist_ok=False)
    pd.DataFrame(rows).to_csv(out/'pool_support.csv',index=False)
    pd.DataFrame(probes).to_csv(out/'smoke_metadata.csv',index=False)
    pd.concat(frames,ignore_index=True).to_csv(out/'smoke_trajectories.csv',index=False)
    report=dict(method='joint_empirical_residual',calibration_year=2018,holdout_year=2019,seed=seed,
                probes=len(probes),support_rows=len(rows),pv_max_kw=PV_MAX_KW,threshold_kw=THRESHOLD_KW,
                eligible_donors=int(library.eligible.sum()),source_sha256=sha(__file__),**library.provenance,
                notes=['Synthetic probes only; 2019 actuals not loaded.','Independent deterministic draws across issues; not a joint multi-issue error model.',
                       'Physical clipping modifies empirical distributions; no explicit night mask.','No season/day-type conditioning; validate before final campaign.',
                       'NPZ hash recorded at load; FORECAST-03 report did not record an original NPZ hash.'])
    (out/'perturbation_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(pd.DataFrame(rows).groupby(['horizon_intervals','pool_level']).pool_size.agg(['count','min','median','max']).to_string())
    print(f'Saved {out}; {len(probes)} synthetic probes')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--library',type=Path,default=ROOT/'results/forecast/residuals/residual_library.npz')
    p.add_argument('--report',type=Path,default=ROOT/'results/forecast/residuals/residual_report.json')
    p.add_argument('--out',type=Path,required=True); p.add_argument('--seed',type=int,required=True)
    a=p.parse_args();audit(ResidualLibrary.load(a.library,a.report),a.out,a.seed)
