"""Launch the isolated, static Q-review shadow tool."""
from pathlib import Path
import argparse,os,subprocess,sys

def main():
 project=Path(__file__).resolve().parents[1]
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--phase',choices=['all','preflight','freeze','shadow','report'],default='all')
 p.add_argument('--output',type=Path,default=project.parent/'reviews/log-scope-review-shadow-20261031');a=p.parse_args()
 subprocess.run([sys.executable,'-B',str(project/'research/log-scope-review-shadow/run_shadow.py'),
   '--phase',a.phase,'--output',str(a.output.resolve())],cwd=project/'research/log-scope-review-shadow',
   env=dict(os.environ,PYTHONHASHSEED='0',PYTHONDONTWRITEBYTECODE='1'),check=True)
if __name__=='__main__':main()
