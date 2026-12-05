"""Offline SUP-01 compatibility audit; never imported by the supervisor.

Recompute live candidates on selected causal source boundaries. Compare with
DT-10 only AFTER deciding. No frozen MPC commands are passed to Supervisor.
Report solver drift rather than masking it or changing tolerances.
"""
import argparse
import json
from pathlib import Path
import sys
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from supervisor import Supervisor, ACTION_TOL_KW, PEAK_TOL_KW
from twin_campaign import reconstruct
from twin_screening import load_inputs, ROOT
from twin_multiscenario import sha


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--screening',type=Path,default=ROOT/'results/digital_twin/DT08A_annual')
    p.add_argument('--dt09',type=Path,default=ROOT/'results/digital_twin/DT09_campaign')
    p.add_argument('--dt10',type=Path,default=ROOT/'results/digital_twin/DT10_campaign')
    p.add_argument('--clean',type=Path,default=ROOT/'results/eda/clean_15min.csv')
    p.add_argument('--forecast-report',type=Path,default=ROOT/'results/forecast/adaptive_validation/forecast_report.json')
    p.add_argument('--residual-report',type=Path,default=ROOT/'results/forecast/residuals/residual_report.json')
    p.add_argument('--library',type=Path,default=ROOT/'results/forecast/residuals/residual_library.npz')
    p.add_argument('--sample-id',type=int,action='append')
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.out.exists(): raise FileExistsError(a.out)
    cfg=json.loads((a.dt10/'config.json').read_text(encoding='utf-8'))
    if cfg['version']!='DT10-v1' or cfg['pilot'] or cfg['only_reactive'] or 8 not in cfg['sizes']:
        raise ValueError('Expected completed full DT10 campaign')
    for name,digest in cfg['dt09_hashes'].items():
        if sha(a.dt09/name)!=digest: raise ValueError('DT09 hash mismatch: '+name)
    for name,digest in cfg['source_hashes'].items():
        if sha(ROOT/'src'/name)!=digest: raise ValueError('Historical source changed: '+name)
    dt09cfg=json.loads((a.dt09/'config.json').read_text(encoding='utf-8'))
    for name,digest in dt09cfg['screening_hashes'].items():
        if sha(a.screening/name)!=digest: raise ValueError('DT08A hash mismatch: '+name)
    archive,forecaster,lib,prov=load_inputs(a.clean,a.forecast_report,a.residual_report,a.library,False)
    if prov!=cfg['data_provenance']: raise ValueError('Data provenance mismatch')
    def read(path): return pd.read_csv(path,float_precision='round_trip')
    sample=read(a.dt10/'samples.csv')
    original=read(a.dt09/'samples.csv')
    pd.testing.assert_frame_equal(sample,original,check_dtype=False,rtol=1e-13,atol=1e-13)
    if len(sample)!=239 or sample.sample_id.nunique()!=239: raise ValueError('Incomplete DT10 sample')
    # Default cases fixed by chronology, not by realized preference/regret.
    if a.sample_id:
        ids=list(dict.fromkeys(a.sample_id))
    else:
        ids=[int(sample.sort_values('sample_id').iloc[0].sample_id)]
        for day in ('2018-11-06','2018-11-28'):
            d=sample[sample.local_date==day].sort_values('sample_id')
            if len(d): ids.append(int(d.iloc[0].sample_id))
        ids=list(dict.fromkeys(ids))
    if not set(ids)<=set(sample.sample_id): raise ValueError('Unknown sample ID')
    b=read(a.screening/'boundaries.csv').set_index(['local_date','source_policy','boundary'],verify_integrity=True)
    donors=read(a.dt09/'scenarios.csv'); donors=donors[(donors['mode']=='pv_only') & donors.scenario_index.between(1,8)]
    old_branches=read(a.dt10/'rollouts.csv'); old_branches=old_branches[old_branches.branch.isin(['MM','RM'])]
    old_decisions=read(a.dt10/'decisions.csv'); old_decisions=old_decisions[(old_decisions['mode']=='pv_only') & (old_decisions.strategy=='mpc_continuation') & (old_decisions.requested_s==8)].set_index('sample_id',verify_integrity=True)
    a.out.mkdir(parents=True,exist_ok=False)
    results=[]; branch_results=[]
    for sid in ids:
        row=sample[sample.sample_id==sid].iloc[0]
        prev=b.loc[(row.local_date,row.source_policy,int(row.boundary)-1)].copy()
        prev['local_date']=row.local_date; prev['source_policy']=row.source_policy; prev['boundary']=int(row.boundary)-1
        # reconstruct uses only past powers and prior source state. This is
        # an offline test harness; Supervisor never receives row/prev/archives.
        c,obs=reconstruct(archive,forecaster,row,prev)
        result=Supervisor(c,lib).decide(obs)
        expected=old_decisions.loc[sid]
        errors=[result.mpc_candidate.p_ref_kw-float(row.first_mpc_kw),
                result.reactive_candidate.p_ref_kw-float(row.first_reactive_kw)]
        refs_match=max(map(abs,errors))<=PEAK_TOL_KW
        chosen_match=result.selected==expected.selected
        actual=pd.DataFrame(result.scenario_records())
        expected_donors=donors[donors.sample_id==sid].sort_values('scenario_index')
        expected_branches=old_branches[old_branches.sample_id==sid]
        if len(actual):
            d=actual[actual.branch=='MM'].sort_values('scenario_index')
            donor_match=(list(d.donor_index)==list(expected_donors.donor_index) and
                         list(d.seed)==list(expected_donors.scenario_seed))
            pairs=actual.merge(expected_branches[['scenario_index','branch','peak_kw']],on=['scenario_index','branch'],how='outer',validate='one_to_one',suffixes=('','_dt10'),indicator=True)
            pairs['peak_difference_kw']=pairs.peak_kw-pairs.peak_kw_dt10
            pairs['sample_id']=sid
            complete=pairs['_merge'].eq('both').all()
            peak_error=float(pairs.peak_difference_kw.abs().max()) if complete else None
            branch_results.extend(pairs.to_dict('records'))
        else:
            donor_match=False; complete=False; peak_error=None
        if not refs_match:
            status='reference_drift_review'
        elif not donor_match or not complete:
            status='scenario_mismatch_review'
        elif peak_error>PEAK_TOL_KW or not chosen_match:
            status='continuation_or_choice_drift_review'
        else:
            status='reproduced'
        rec=dict(sample_id=sid,local_date=row.local_date,source_policy=row.source_policy,
            status=status,mpc_ref_difference_kw=errors[0],reactive_ref_difference_kw=errors[1],
            frozen_mpc_ref_kw=row.first_mpc_kw,frozen_reactive_ref_kw=row.first_reactive_kw,
            dt10_selected=expected.selected,dt10_delta_kw=expected.mean_delta_kw,
            dt10_effective_s=expected.effective_s,donors_match=donor_match,
            complete_branch_match=bool(complete),max_branch_peak_error_kw=peak_error,
            selection_match=bool(chosen_match),**result.decision_record())
        results.append(rec)
        pd.DataFrame(results).to_csv(a.out/'comparisons.csv',index=False)
        pd.DataFrame(branch_results).to_csv(a.out/'branches.csv',index=False)
        print(f'{sid}: {status}; selected={result.selected}; DT10={expected.selected}; reference errors={errors}',flush=True)
    config=dict(sample_ids=ids,data_provenance=prov,action_equality_tolerance_kw=ACTION_TOL_KW,
        replay_comparison_tolerance_kw=PEAK_TOL_KW,
        sources={name:sha(ROOT/'src'/name) for name in ('supervisor.py','tests/replay_supervisor_dt10.py')},
        notes='Offline compatibility audit; no frozen candidate passed to supervisor. Review any drift; not independent validation.')
    (a.out/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    if any(r['status']!='reproduced' for r in results):
        print('Review differences before SUP-02; do not change solver tolerances automatically.')
        raise SystemExit(2)
    print(f'{len(results)} DT10 boundaries reproduced.')


if __name__=='__main__': main()
