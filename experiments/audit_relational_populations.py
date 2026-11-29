"""Fail closed when local history cannot certify untouched confirmation graphs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.research.log_adapter import file_hash
from experiments.run_relational_log_ab import write_json


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    registry=ROOT/'datasets/benchmark_sources/research_registry.json'
    entries=[e for e in json.loads(registry.read_text())['datasets'] if e['group']=='rebac_oral_full' and e['family'] in {'eWorkforce','e-doc'}]
    rows=[]
    for entry in entries:
        receipts=[]
        paths=[ROOT/'outputs/research/source_validation'/entry['id']/'validation.json',
               ROOT/'outputs/research/graph_validation'/(entry['id']+'.json')]
        for path in paths:
            if not path.exists():continue
            data=json.loads(path.read_text())
            receipts.append(dict(path=str(path),sha256=file_hash(path),status=data.get('status'),
                source_sha256=data.get('source_sha256'),historical_use='reference/native full-permission semantics evaluated'))
        rows.append(dict(population=entry['id'],family=entry['family'],size=entry['size_parameter'],replica=entry['source_replica'],
            source_sha256=entry['sha256'],history_receipts=receipts,
            eligible_for_untouched_confirmation=False,
            exclusion_reason='historical graph/reference evaluation exists' if receipts else 'no complete usage ledger proving untouched status'))
    write_json(args.output,dict(kind='pre_confirmation_population_history_audit',registry_sha256=file_hash(registry),populations=rows,
        counts={f:dict(total=sum(r['family']==f for r in rows),eligible=0,required=8) for f in ['eWorkforce','e-doc']},
        status='insufficient_unseen_populations',confirmation_manifest=None,
        decision='Stop at development; no historical graph is relabelled as new validation/test.',
        scope='conservative local receipt audit: cannot establish that prior truth/graph results were never inspected or used for configuration selection; exclusion does not assert every graph trained a miner'))
    print(json.dumps(dict(status='insufficient_unseen_populations',eligible=0,total=len(rows))))


if __name__=='__main__':main()
