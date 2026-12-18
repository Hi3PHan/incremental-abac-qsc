"""Launch the isolated, gated M0/rejection-memory pilot."""
import argparse
import os
from pathlib import Path
import subprocess
import sys


def main():
    project=Path(__file__).resolve().parents[1]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=['all','preflight','dev','freeze','pilot','timing','report'],default='all')
    parser.add_argument('--output',type=Path,default=project.parent/'reviews/log-review-memory-pilot-20261028')
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args();source=project/'research/log-review-memory-pilot/source'
    subprocess.run([sys.executable,str(source/'experiments/run_review_memory_pilot.py'),
        '--phase',args.phase,'--output',str(args.output.resolve()),'--workspace',str(project.parent),
        '--workers',str(args.workers)],cwd=source,env=dict(os.environ,PYTHONHASHSEED='0'),check=True)


if __name__=='__main__':main()
