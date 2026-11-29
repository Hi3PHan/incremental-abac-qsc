"""Independent author-Java semantics check for sources and selected exports."""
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
from src.research.parser import parse


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('campaign',type=Path)
    ap.add_argument('--seed',type=int,default=307)
    ap.add_argument('--workers',type=int,default=3)
    args=ap.parse_args();root=args.campaign.resolve()
    manifest=json.loads((root/'manifest.json').read_text())
    results=json.loads((root/'results.json').read_text())
    cases=[];cache={}
    for entry in manifest['datasets']:
        ds=parse(ROOT/entry['path'],allow_source_repairs=True);e=Evaluator(ds.catalogue)
        cache[entry['family']]=e
        cases.append((entry['family'],'source',ROOT/entry['path'],e.policy(ds.reference_rules)))
    for row in results:
        selected=(row['method']=='full_acl_dtrm' or
                  (row['method']=='hybrid' and row['seed']==args.seed and row['completeness']==.6
                   and row['initial_negatives']==0))
        if not selected or row['status']!='completed':continue
        folder=Path(row['config']).parent/'learned'
        rules=[rule_from_json(r) for r in json.loads((folder/'policy.json').read_text())['rules']]
        if not rules:continue
        combined=folder/'combined.oral'
        combined.write_text((folder/'objects.oral').read_text()+(folder/'policy.oral').read_text())
        name=row['key'].split('/',1)[1].replace('/','_')
        cases.append((row['family'],name,combined,cache[row['family']].policy(rules)))
    compile_bridge('ORAL2') # compile once before concurrent evaluation
    def verify(case):
        family,name,path,expected=case
        folder=root/'native_validation'/family/name
        try:
            permissions,process=author_permissions(path,'ORAL2',folder,timeout=120)
            e=cache[family];actual=e.permission_bits(permissions)
            return dict(family=family,case=name,status='matched' if actual==expected else 'mismatch',
                        extra=(actual&~expected).bit_count(),missing=(expected&~actual).bit_count(),
                        permissions=actual.bit_count(),process=process)
        except Exception as exc:
            return dict(family=family,case=name,status='failed',error=str(exc))
    with ThreadPoolExecutor(max_workers=args.workers) as pool:rows=list(pool.map(verify,cases))
    report=dict(evaluator='author Java ResearchOralBridge; evaluation only, not native miner replication',
                cases=rows,matched=sum(r['status']=='matched' for r in rows),total=len(rows))
    (root/'native_validation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(total=len(rows),matched=report['matched'])))
    return int(report['matched']!=len(rows))


if __name__=='__main__':raise SystemExit(main())
