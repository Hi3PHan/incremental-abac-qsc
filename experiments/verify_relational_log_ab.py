"""Compare authors' Java evaluator with OUR learned exports; no source policy."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.research.baselines import author_permissions,compile_bridge
from src.research.evaluate import Evaluator
from src.research.io import rule_from_json
from src.research.log_adapter import load_catalogue,file_hash


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('campaign',type=Path)
    ap.add_argument('--seed',type=int,default=1103)
    ap.add_argument('--workers',type=int,default=3)
    ap.add_argument('--arms',nargs='+',default=['A_all','B_all'])
    args=ap.parse_args();campaign=args.campaign.resolve()
    rows=json.loads((campaign/'results.json').read_text())
    selected=[r for r in rows if r['status']=='completed' and r['seed']==args.seed and r['arm'] in set(args.arms)]
    if not selected:raise ValueError('no jobs match the requested seed and arms')
    compile_bridge('ORAL2')
    def verify(row):
        learned=Path(row['worker']).parent/'learned';path=learned/'combined.oral'
        try:
            c=load_catalogue(row['graph']);e=Evaluator(c)
            rules=[rule_from_json(r) for r in json.loads((learned/'policy.json').read_text())['rules']]
            expected=e.policy(rules)
            if not rules:return dict(key=row['key'],status='empty_policy',permissions=0)
            permissions,process=author_permissions(path,'ORAL2',campaign/'java_checks'/row['key'],timeout=120)
            actual=e.permission_bits(permissions)
            return dict(key=row['key'],status='matched' if actual==expected else 'mismatch',
                extra=(actual&~expected).bit_count(),missing=(expected&~actual).bit_count(),
                permissions=actual.bit_count(),learned_file_sha256=file_hash(path),process=process)
        except Exception as exc:return dict(key=row['key'],status='failed',error=str(exc))
    with ThreadPoolExecutor(max_workers=args.workers) as pool:checks=list(pool.map(verify,selected))
    report=dict(scope='learned policies only, complete public graph, no target/source policy',
                checks=checks,total=len(checks),matched=sum(c['status']=='matched' for c in checks),source_policy_reads=0)
    (campaign/'native_checks.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(total=report['total'],matched=report['matched'])))
    return int(any(c['status'] not in {'matched','empty_policy'} for c in checks))


if __name__=='__main__':raise SystemExit(main())
