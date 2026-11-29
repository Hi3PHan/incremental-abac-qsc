"""Launch the isolated, gated structural-evidence core pilot."""
import argparse
import os
from pathlib import Path
import subprocess
import sys


def main():
    project=Path(__file__).resolve().parents[1]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=['all','preflight','snapshot','dev','freeze','pilot','timing','report'],default='all')
    parser.add_argument('--output',type=Path,default=project.parent/'reviews/log-evidence-core-pilot-20261029')
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args();source=project/'research/log-evidence-core-pilot/source'
    subprocess.run([sys.executable,str(source/'experiments/run_evidence_core_pilot.py'),
        '--phase',args.phase,'--output',str(args.output.resolve()),'--workspace',str(project.parent),
        '--workers',str(args.workers)],cwd=source,env=dict(os.environ,PYTHONHASHSEED='0'),check=True)


if __name__=='__main__':main()
