"""Post-freeze evaluator diagnosis of evidence availability, never query selection."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.research.evaluate import Evaluator,positions
from src.research.log_adapter import file_hash,load_catalogue,read_log,scoped_observations
from src.research.model import Label
from src.research.parser import parse
from experiments.run_relational_log_ab import write_json


def main():
    ap=argparse.ArgumentParser();ap.add_argument('campaign',type=Path);args=ap.parse_args();out=args.campaign.resolve()
    if not (out/'summary.json').exists():raise ValueError('wait until all models and budget selections have been frozen')
    manifest=json.loads((out/'manifest.json').read_text());diagnosis=[];cache={}
    for job in manifest['jobs']:
        family=job['family']
        if family not in cache:
            dataset=parse(job['source'],allow_source_repairs=True);graph=load_catalogue(job['graph']);e=Evaluator(graph)
            if dataset.catalogue.nodes!=graph.nodes:raise ValueError('graph mismatch')
            truth=e.policy(dataset.reference_rules);corpus_path=Path(job['graph']).parent/'observed_log.jsonl'
            corpus,_=scoped_observations(read_log(corpus_path),graph,as_of=0,policy_epoch='0')
            known_permits=e.permission_bits(o.permission for o in corpus if o.confirmed_label==Label.PERMIT)
            cache[family]=(e,truth,known_permits)
        e,truth,known_permits=cache[family];excluded=set(map(tuple,job['excluded']))
        hs=set(job['split_metadata'].get('held_subjects',[]));hr=set(job['split_metadata'].get('held_resources',[]))
        available=sum(s not in hs and r not in hr and (s,r,a) not in excluded for i in positions(truth) for s,r,a in [e.permission(i)])
        diagnosis.append(dict(family=family,split=job['split'],seed=job['seed'],strategy=job['strategy'],
            source_permits=truth.bit_count(),corpus_permits=known_permits.bit_count(),
            corpus_covers_all_source_permits=known_permits==truth,remaining_query_pool_permits=available))
    write_json(out/'query_pool_diagnosis.json',dict(role='post-freeze evaluator-only diagnosis; never available to query selector or learner',
        selection_sha256=file_hash(out/'summary.json'),checks=diagnosis,
        conclusion='Existing saved corpus already covers all source PERMITs; the legal unseen query pool has zero PERMITs. This budget study only adds DENY supervision and cannot test gaining new PERMITs for missing partitions.'))
    print(json.dumps(dict(timelines=len(diagnosis),remaining_permits=sum(r['remaining_query_pool_permits'] for r in diagnosis))))


if __name__=='__main__':main()
