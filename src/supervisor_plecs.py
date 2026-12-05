"""SUP-03: load frozen supervisor, audit decisions and virtual scenarios for RPC.
No plant timeline or future measured powers enter the supervisor.
"""
import json
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from control_contract import decision_record


def load_supervisor(controller, mpc_meta, residual_report, library_path):
    """Reuse SUP-02 frozen provenance. Reject wrong input before opening PLECS."""
    from forecast_uncertainty import ResidualLibrary
    from supervisor import Supervisor, MAX_SCENARIOS, ACTION_TOL_KW, PEAK_TOL_KW
    from supervisor_experiments import FROZEN_PROVENANCE, SOURCES, sha
    residual_report, library_path = Path(residual_report), Path(library_path)
    report = json.loads(residual_report.read_text(encoding='utf-8'))
    if (report['input_sha256'] != mpc_meta['clean_sha256'] or
            report['forecast02_report_sha256'] != mpc_meta['forecast_report_sha256']):
        raise ValueError('Residual / MPC forecast provenance mismatch')
    provenance = dict(clean_sha256=mpc_meta['clean_sha256'],
                      forecast_report_sha256=mpc_meta['forecast_report_sha256'],
                      library_sha256=sha(library_path), report_sha256=sha(residual_report),
                      input_sha256=report['input_sha256'])
    if provenance != FROZEN_PROVENANCE:
        raise ValueError('SUP03 requires the frozen SUP02 provenance')
    library = ResidualLibrary.load(library_path, residual_report)
    for key, value in library.provenance.items():
        if provenance.get(key) != value:
            raise ValueError('Residual library changed during load')
    meta = dict(data_provenance=provenance, max_scenarios=MAX_SCENARIOS,
                action_tolerance_kw=ACTION_TOL_KW, peak_tolerance_kw=PEAK_TOL_KW,
                scenario_seed_first=42, continuation='causal_mpc', score='mean_peak_kw',
                fallback='mpc_only_if_no_completed_donors', tie='mpc',
                residual_report=str(residual_report.resolve()),
                library_path=str(library_path.resolve()),
                source_sha256={p:sha(Path(__file__).with_name(p)) for p in (*SOURCES,'supervisor_plecs.py')})
    return Supervisor(controller, library), meta


def _default(x):
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, pd.Timestamp):
        return x.isoformat()
    raise TypeError(type(x).__name__)


class SupervisorJournal:
    """Durable pre-RPC decision log, separate from completed electrical steps.

    The final decision may lack a completed RPC step on failure. Never replay
    or retry that action automatically. Scenario timings/counts repeat by branch.
    """
    def __init__(self, out):
        self.out = Path(out)
        self.decisions = self.scenarios = None
        self.n = self.pairs = self.solves = 0
        self.real_solves = 0
        self.reasons = Counter()
        self.selected = Counter()

    def __enter__(self):
        self.decisions = (self.out/'supervisor_decisions.jsonl').open('x',encoding='utf-8')
        try:
            self.scenarios = (self.out/'supervisor_scenarios.jsonl').open('x',encoding='utf-8')
        except BaseException:
            self.decisions.close()
            raise
        return self

    def __exit__(self, *args):
        self.decisions.close()
        self.scenarios.close()

    def record(self, k, obs, result):
        audit = result.decision_record()
        rows = result.scenario_records()
        if k != self.n or audit['sup_boundary'] != k:
            raise RuntimeError('Supervisor decision boundary mismatch')
        if k and (audit['sup_soc_pu'] != obs.soc_pu or audit['sup_peak_hist_kw'] != obs.peak_kw):
            raise RuntimeError('Supervisor not synchronized to measured plant')
        if result.selected not in ('mpc','reactive') or audit['sup_selected'] != result.selected:
            raise RuntimeError('Invalid selected policy')
        candidate = result.mpc_candidate if result.selected == 'mpc' else result.reactive_candidate
        if (result.decision.p_ref_kw != candidate.p_ref_kw or
                result.decision.p_ref_kw != audit['sup_reference_kw']):
            raise RuntimeError('Invalid selected reference')
        s = audit['sup_effective_s']
        if (not 0 <= s <= 8 or len(rows) != 2*s or
                {(r['scenario_index'],r['branch']) for r in rows} !=
                {(i,b) for i in range(1,s+1) for b in ('MM','RM')} or
                any(r['boundary'] != k for r in rows)):
            raise RuntimeError('Invalid scenario pair count or identity')
        virtual = sum(r['pair_mpc_solves'] for r in rows if r['branch']=='MM')
        if virtual != audit['sup_virtual_mpc_solves'] or audit['sup_real_mpc_solves'] != int(k>0):
            raise RuntimeError('MPC solve count mismatch')
        record = dict(**decision_record(obs,result.decision), **audit)
        self.decisions.write(json.dumps(record,allow_nan=False,default=_default)+'\n')
        self.decisions.flush()
        for row in rows:
            self.scenarios.write(json.dumps(row,allow_nan=False,default=_default)+'\n')
        self.scenarios.flush()
        self.n += 1
        self.pairs += s
        self.solves += virtual
        self.real_solves += int(k>0)
        self.reasons[audit['sup_reason']] += 1
        self.selected[result.selected] += 1
        return audit

    def summarize(self, steps):
        """After successful RPC completion, reconcile the journal with steps.csv."""
        if len(steps)!=self.n or list(steps.sup_boundary)!=list(range(self.n)):
            raise RuntimeError('Incomplete supervisor / RPC alignment')
        for a,b in [('P_ref_kW','sup_reference_kw')]:
            if not np.allclose(steps[a],steps[b],atol=1e-9,rtol=0):
                raise RuntimeError('RPC requested command differs from selected command')
        if (int(steps.sup_effective_s.sum())!=self.pairs or
            int(steps.sup_virtual_mpc_solves.sum())!=self.solves or
            int(steps.sup_real_mpc_solves.sum())!=self.real_solves or
            dict(Counter(steps.sup_reason))!=dict(self.reasons) or
            dict(Counter(steps.sup_selected))!=dict(self.selected)):
            raise RuntimeError('Supervisor counters mismatch')
        if self.n>1:
            for a,b in [('sup_soc_pu','SOC_pu'),('sup_peak_hist_kw','P_peak_kW')]:
                if not np.allclose(steps[a].iloc[1:],steps[b].iloc[:-1],atol=1e-9,rtol=0):
                    raise RuntimeError('Measured state synchronization mismatch')
        error = (steps.P_BESS_avg_kW-steps.P_ref_kW).abs()
        elapsed = steps.sup_elapsed_s.to_numpy(float)
        if not np.isfinite(elapsed).all() or (elapsed<0).any():
            raise RuntimeError('Invalid supervisor timing')
        # Read after journal handles are closed. Keep JSONL as original evidence.
        rows = [json.loads(l) for l in (self.out/'supervisor_scenarios.jsonl').read_text(encoding='utf-8').splitlines()]
        if len(rows)!=2*self.pairs:
            raise RuntimeError('Scenario journal incomplete')
        if rows:
            pd.DataFrame(rows).to_csv(self.out/'supervisor_scenarios.csv',index=False)
        else:
            pd.DataFrame(columns=['boundary','scenario_index','branch','first_reference_kw','peak_kw']).to_csv(self.out/'supervisor_scenarios.csv',index=False)
        return dict(decisions=self.n, selection_reasons=dict(self.reasons), selected=dict(self.selected),
                    evaluated_boundaries=int((steps.sup_effective_s>0).sum()), scenario_pairs=self.pairs,
                    real_mpc_solves=self.real_solves, virtual_mpc_solves=self.solves,
                    total_mpc_solves=self.real_solves+self.solves,
                    decision_time_sum_s=float(elapsed.sum()), decision_time_max_s=float(elapsed.max()),
                    max_bess_tracking_error_kw=float(error.max()), mean_bess_tracking_error_kw=float(error.mean()))
