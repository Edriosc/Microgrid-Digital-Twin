"""Install SUP03 into the exact reviewed experiments.py, without touching SUP02.
Run from the repository root after extracting the ZIP. Refuses unknown edits.
"""
from pathlib import Path
import hashlib
import os
import sys
import tempfile

BASE_BLOB = '68885653d0c89959b03ed704f42d2067a877311f'
MARKER = '# SUP03-v1 supervisor integration'


def git_blob(data):
    return hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()


def transform(s):
    def replace(old,new):
        nonlocal s
        if s.count(old)!=1:
            raise ValueError(f'Expected exactly one anchor: {old[:120]!r}')
        s=s.replace(old,new,1)
    replace('import argparse\n', 'import argparse\nfrom contextlib import nullcontext\n'+MARKER+'\n')
    replace('reactive=None, mpc=False, forecast_report=None):',
            'reactive=None, mpc=False, forecast_report=None,\n                   supervisor=False, residual_report=None, library_path=None):')
    replace('Run fixed, reactive or nominal MPC policy;', 'Run fixed, reactive, nominal MPC or supervisor policy;')
    replace('    if mpc:\n        from mpc_control import THRESHOLD',
            '    if mpc and supervisor:\n        raise ValueError("Choose MPC or supervisor, not both")\n    if not supervisor and (residual_report is not None or library_path is not None):\n        raise ValueError("Residual inputs require supervisor policy")\n    if mpc or supervisor:\n        from mpc_control import THRESHOLD')
    replace('forecast_report requires MPC policy', 'forecast_report requires MPC or supervisor policy')
    replace('        controller, mpc_meta = None, None\n        if mpc:',
            '        controller, mpc_meta = None, None\n        supervisor_controller, supervisor_meta, journal = None, None, None\n        if mpc or supervisor:')
    replace('            mpc_meta["initial_history_sha256"] = sha256(out/"mpc_initial_history.csv")\n',
            '''            mpc_meta["initial_history_sha256"] = sha256(out/"mpc_initial_history.csv")
            if supervisor:
                from supervisor_plecs import load_supervisor, SupervisorJournal
                supervisor_controller, supervisor_meta = load_supervisor(
                    controller, mpc_meta,
                    residual_report or ROOT/'results/forecast/residuals/residual_report.json',
                    library_path or ROOT/'results/forecast/residuals/residual_library.npz')
                journal = SupervisorJournal(out)
''')
    replace("'policy': 'mpc' if mpc else", "'policy': 'supervisor' if supervisor else 'mpc' if mpc else")
    replace('None if (mpc or reactive is not None) else p_ref_kw', 'None if (mpc or supervisor or reactive is not None) else p_ref_kw')
    replace("        if mpc:\n            config['mpc_config'] = mpc_meta\n            config['bess_model'] = mpc_meta['bess_model']\n", 
            "        if mpc or supervisor:\n            config['mpc_config'] = mpc_meta\n            config['bess_model'] = mpc_meta['bess_model']\n        if supervisor:\n            config['supervisor_config'] = supervisor_meta\n")
    replace("as plant, (out/'steps.csv').open('x', newline='', encoding='utf-8') as f:",
            "as plant, (out/'steps.csv').open('x', newline='', encoding='utf-8') as f, (journal if journal is not None else nullcontext()):")
    replace('                if controller is not None:\n                    decision, mpc_audit = controller.decide(observation)',
            '''                if supervisor_controller is not None:
                    if controller.k != k:
                        raise RuntimeError('Supervisor controller counter mismatch before decision')
                    result = supervisor_controller.decide(observation)
                    if controller.k != k+1:
                        raise RuntimeError('Supervisor controller counter mismatch after decision')
                    decision = result.decision
                    mpc_audit = journal.record(k, observation, result)
                elif controller is not None:
                    decision, mpc_audit = controller.decide(observation)''')
    replace("        df.to_csv(out/'daily_energy.csv', index=False)\n", 
            "        if journal is not None:\n            report['supervisor'] = journal.summarize(rows)\n            report['checks']['supervisor_rpc_alignment'] = True\n            report['approved'] = all(report['checks'].values())\n        df.to_csv(out/'daily_energy.csv', index=False)\n")
    replace("choices=('fixed','reactive','mpc'), default='fixed'", "choices=('fixed','reactive','mpc','supervisor'), default='fixed'")
    replace("    p.add_argument('--threshold-kw', type=float, help='Metric threshold; also control threshold for reactive')", 
            "    p.add_argument('--residual-report', type=Path, help='Frozen FORECAST-03 report for supervisor')\n    p.add_argument('--library', type=Path, help='Frozen FORECAST-03 residual library for supervisor')\n    p.add_argument('--threshold-kw', type=float, help='Metric threshold; also control threshold for reactive')")
    replace("    if a.forecast_report is not None and a.policy != 'mpc':\n        p.error('--forecast-report requires --policy mpc')", 
            "    if a.forecast_report is not None and a.policy not in ('mpc','supervisor'):\n        p.error('--forecast-report requires --policy mpc or supervisor')\n    if a.policy != 'supervisor' and (a.residual_report is not None or a.library is not None):\n        p.error('--residual-report/--library require --policy supervisor')")
    replace("mpc=a.policy == 'mpc', forecast_report=a.forecast_report)", 
            "mpc=a.policy == 'mpc', forecast_report=a.forecast_report,\n                            supervisor=a.policy == 'supervisor', residual_report=a.residual_report,\n                            library_path=a.library)")
    compile(s, 'src/experiments.py', 'exec')
    return s


def main():
    path=Path('src/experiments.py')
    for name in ('src/supervisor.py','src/supervisor_experiments.py','src/supervisor_plecs.py','src/tests/test_supervisor_plecs.py'):
        if not Path(name).is_file():
            raise SystemExit('Missing '+name+'; extract ZIP in repository root with SUP01/02 installed')
    raw=path.read_bytes(); normalized=raw.replace(b'\r\n',b'\n')
    s=normalized.decode('utf-8')
    if MARKER in s:
        raise SystemExit('SUP03 marker already present; no change. Inspect git diff and run tests.')
    if git_blob(normalized)!=BASE_BLOB and git_blob(raw)!=BASE_BLOB:
        raise SystemExit('Unexpected experiments.py version. No change. Send git diff -- src/experiments.py and git hash-object src/experiments.py')
    result=transform(s).encode('utf-8')
    if b'\r\n' in raw:
        result=result.replace(b'\n',b'\r\n')
    fd,tmp=tempfile.mkstemp(prefix='experiments.sup03.',suffix='.tmp',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as f:
            f.write(result)
        os.chmod(tmp,path.stat().st_mode)
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)
    print('SUP03 installed. Only src/experiments.py patched; SUP01/02 unchanged.')

if __name__=='__main__': main()
