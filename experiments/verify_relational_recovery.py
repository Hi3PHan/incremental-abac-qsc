"""Native decision checks of learned exports, without reference or heldout reads."""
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
from experiments.run_relational_log_ab import write_json


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('campaign',type=Path)
    ap.add_argument('--workers',type=int,default=3);args=ap.parse_args();campaign=args.campaign.resolve()
    rows=json.loads((campaign/'results.json').read_text());selected=[r for r in rows if r['status']=='completed']
    prior=campaign/'native_checks.json';cache={}
    if prior.exists():cache={r['key']:r for r in json.loads(prior.read_text())['checks'] if r['status']=='matched'}
    compile_bridge('ORAL2')
    def verify(row):
        learned=Path(row['worker']).parent/'learned';path=learned/'combined.oral';sha=file_hash(path)
        if row['key'] in cache and cache[row['key']].get('learned_file_sha256')==sha:
            return dict(cache[row['key']],reused_exact_export_check=True)
        try:
            e=Evaluator(load_catalogue(row['graph']))
            rules=[rule_from_json(r) for r in json.loads((learned/'policy.json').read_text())['rules']]
            expected=e.policy(rules)
            actual,process=author_permissions(path,'ORAL2',campaign/'java_checks'/row['key'],timeout=120)
            native=e.permission_bits(actual)
            return dict(key=row['key'],status='matched' if expected==native else 'mismatch',
                extra=(native&~expected).bit_count(),missing=(expected&~native).bit_count(),
                learned_file_sha256=sha,permissions=native.bit_count(),process=process)
        except Exception as exc:return dict(key=row['key'],status='failed',error=str(exc))
    with ThreadPoolExecutor(max_workers=args.workers) as pool:checks=list(pool.map(verify,selected))
    report=dict(scope='complete public universe; all completed recorded learned models; no reference policy or validation labels',
        checks=checks,total=len(checks),matched=sum(r['status']=='matched' for r in checks),source_policy_reads=0)
    write_json(campaign/'native_checks.json',report);print(json.dumps(dict(total=report['total'],matched=report['matched'])))
    return int(report['matched']!=report['total'])


if __name__=='__main__':raise SystemExit(main())
