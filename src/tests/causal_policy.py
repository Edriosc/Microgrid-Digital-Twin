"""CAUSAL-03 real PLECS RPC test: same prefix, same decision; different future, later response."""
import argparse
import sys
from pathlib import Path
import json
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import run_experiment, check_case, write_json
from reactive_control import ReactiveConfig


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--original',type=Path,default=Path('results/experiments/causal01/plant'))
    p.add_argument('--variant',type=Path,default=Path('results/causal_tests/causal02/case'))
    p.add_argument('--out',type=Path,default=Path('results/causal_tests/causal03'))
    a=p.parse_args()
    ma,ta=check_case(a.original)
    mb,tb=check_case(a.variant)
    if ma['model_sha256']!=mb['model_sha256'] or ma['local_date']!=mb['local_date'] or ma['split']!='validation' or mb['split']!='validation':
        raise ValueError('Expected the same validation day and model')
    expected=np.zeros((len(ta),2)); expected[1]=[10.,5.]
    np.testing.assert_allclose(tb[['load_kw','pv_kw']].to_numpy()-ta[['load_kw','pv_kw']].to_numpy(),expected,atol=1e-6,rtol=0)
    a.out.mkdir(parents=True,exist_ok=False)
    # 35 kW only to activate discharge in the known short diagnostic test.
    # 0.95 is the preliminary sizing assumption, not a calibrated efficiency.
    cfg=ReactiveConfig(35.,'pv_only',.95,.95)
    ra=run_experiment(a.out/'original',case=a.original,steps=3,reactive=cfg)
    rb=run_experiment(a.out/'variant',case=a.variant,steps=3,reactive=cfg)
    x,y=[pd.read_csv(a.out/name/'steps.csv') for name in ('original','variant')]
    data=pd.DataFrame({'action_start_s':x.time_s-15.,'observation_s_original':x.decision_observation_time_s,
          'observation_s_variant':y.decision_observation_time_s,
          'net_original_kw':x.decision_net_kw,'net_variant_kw':y.decision_net_kw,
          'reference_original_kw':x.P_ref_kW,'reference_variant_kw':y.P_ref_kW,
          'reference_delta_kw':y.P_ref_kW-x.P_ref_kW})
    def grid(d):
        return bool(pd.isna(d.decision_observation_time_s.iloc[0]) and
             np.array_equal(d.decision_observation_time_s.iloc[1:].to_numpy(),[15.,30.]) and
             np.array_equal(d.time_s.to_numpy(),[15.,30.,45.]))
    checks={'both_energy_validations':bool(ra['approved'] and rb['approved']),
            'initial_zero_both':bool(x.P_ref_kW.iloc[0]==0 and y.P_ref_kW.iloc[0]==0),
            'causal_observation_grid':grid(x) and grid(y),
            'same_decision_t15':bool(abs(data.reference_delta_kw.iloc[1])<=.001),
            'nonzero_discharge_t15':bool(3.5<=x.P_ref_kW.iloc[1]<=4.5 and 3.5<=y.P_ref_kW.iloc[1]<=4.5),
            'perturbation_affects_next_decision_t30':bool(4.<=data.reference_delta_kw.iloc[2]<=6.)}
    report={'checks':checks,'approved':all(checks.values()),'delta_action_t15_kw':float(data.reference_delta_kw.iloc[1]),
            'delta_action_t30_kw':float(data.reference_delta_kw.iloc[2]),'diagnostic_threshold_kw':35.}
    data.to_csv(a.out/'decision_comparison.csv',index=False)
    write_json(a.out/'causality_report.json',report)
    print(data.to_string(index=False)); print(json.dumps(report,indent=2))
    return 0 if report['approved'] else 1


if __name__=='__main__':
    raise SystemExit(main())
