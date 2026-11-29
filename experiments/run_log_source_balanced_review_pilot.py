"""Launch the isolated, gated source-balanced review pilot."""
from pathlib import Path
import argparse,os,subprocess,sys


def main():
    project=Path(__file__).resolve().parents[1]
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase',choices=['all','preflight','dev','freeze','pilot','timing','report'],default='all')
    p.add_argument('--output',type=Path,default=project.parent/'reviews/log-source-balanced-review-pilot-20261031')
    p.add_argument('--workers',type=int,default=4)
    a=p.parse_args();source=project/'research/log-source-balanced-review-pilot/source'
    subprocess.run([sys.executable,'-B',str(source/'experiments/run_balanced_review_pilot.py'),
        '--phase',a.phase,'--output',str(a.output.resolve()),'--workers',str(a.workers)],
        cwd=source,env=dict(os.environ,PYTHONHASHSEED='0'),check=True)


if __name__=='__main__':main()
