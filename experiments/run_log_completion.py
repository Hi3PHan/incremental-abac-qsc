"""Run the isolated log-completion study without changing JSON/ReBAC defaults."""
import argparse
import hashlib
import gzip
import json
from pathlib import Path
import os
import subprocess
import sys


def main():
    project=Path(__file__).resolve().parents[1]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',default='all',choices=['all','preflight','regression','dev','queue','freeze','verify','confirmation','timing','report','figures'])
    parser.add_argument('--output',type=Path,default=project.parent/'reviews/log-completion-20261027')
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args();source=project/'research/log-completion/source'
    phases=['preflight','regression','dev','queue','freeze','verify','confirmation','timing','report','figures'] if args.phase=='all' else [args.phase]
    env=dict(os.environ,PYTHONHASHSEED='0')
    existing_freeze=args.output.resolve()/'frozen_protocol.json'
    if args.phase=='all' and existing_freeze.exists():
        frozen=json.loads(existing_freeze.read_text())
        assert all(hashlib.sha256((source/name).read_bytes()).hexdigest()==digest for name,digest in frozen['source_files'].items()), 'Frozen source changed'
        phases=[p for p in phases if p not in {'preflight','regression','dev','queue','freeze'}]
    for phase in phases:
        if phase=='figures':
            figure_env=dict(env,MPLCONFIGDIR=str(args.output.resolve()/'.mpl-cache'))
            subprocess.run([sys.executable,str(project/'research/log-completion/plot_reports.py'),
                '--output',str(args.output.resolve())],cwd=source,env=figure_env,check=True)
            continue
        if phase=='verify':
            subprocess.run([sys.executable,str(project/'research/log-completion/verify_global.py'),
                '--output',str(args.output.resolve()),'--workers',str(args.workers)],cwd=source,env=env,check=True)
            continue
        workspace=project.parent
        if phase=='regression':
            # Materialize the tiny archived comparator pack; full historical runs are not required.
            if not (args.output.resolve()/'seed_registry.json').exists():
                subprocess.run([sys.executable,str(source/'experiments/run_log_completion.py'),
                    '--phase','preflight','--output',str(args.output.resolve()),'--workspace',str(project.parent)],cwd=source,env=env,check=True)
            fixture_path=project/'research/log-completion/fixtures/regression.json.gz'
            with gzip.open(fixture_path,'rt') as stream:fixture=json.load(stream)
            workspace=args.output.resolve()/'.baseline_workspace'
            oldroot=workspace/'reviews/seed-repair-20261019/results'
            for i,case in enumerate(fixture['cases']):
                folder=Path('runs/seed_confirmation/fixture')/str(i)
                target=oldroot/folder;target.mkdir(parents=True,exist_ok=True)
                summary=dict(case['summary'],folder=folder.as_posix())
                (target/'summary.json').write_text(json.dumps(summary))
                (target/'batch_policies.json').write_text(json.dumps(case['batch_policies']))
        subprocess.run([sys.executable,str(source/'experiments/run_log_completion.py'),
            '--phase',phase,'--output',str(args.output.resolve()),'--workspace',str(workspace),
            '--workers',str(args.workers)],cwd=source,env=env,check=True)


if __name__=='__main__':main()
