"""Launch the isolated M0 normalization/partition recovery pilot."""
import argparse
import os
from pathlib import Path
import subprocess
import sys


def main():
    project=Path(__file__).resolve().parents[1]
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase',choices=['all','preflight','freeze','pilot','analyze','timing','report'],default='all')
    p.add_argument('--output',type=Path,default=project.parent/'reviews/log-workflow-recovery-pilot-20261028')
    p.add_argument('--workers',type=int,default=4)
    a=p.parse_args();source=project/'research/log-workflow-recovery-pilot/source'
    subprocess.run([sys.executable,str(source/'experiments/run_workflow_recovery_pilot.py'),
        '--phase',a.phase,'--output',str(a.output.resolve()),'--workspace',str(project.parent),'--workers',str(a.workers)],
        cwd=source,env=dict(os.environ,PYTHONHASHSEED='0'),check=True)


if __name__=='__main__':main()
