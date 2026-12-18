"""Audit query receipts, heldout exclusions, budget prefixes and paired matrices."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.run_relational_log_ab import write_json


def main():
    ap=argparse.ArgumentParser();ap.add_argument('campaign',type=Path);args=ap.parse_args();out=args.campaign.resolve()
    manifest=json.loads((out/'manifest.json').read_text());checks=[]
    for job in manifest['jobs']:
        folder=Path(job['folder']);trace=json.loads((folder/'query_trace.json').read_text());requests=[tuple(r['request']) for r in trace]
        forbidden=set(map(tuple,job['excluded']));held_subjects=set(job['split_metadata'].get('held_subjects',[]));held_resources=set(job['split_metadata'].get('held_resources',[]))
        assert len(requests)==len(set(requests))==200
        assert not set(requests)&forbidden
        assert all(s not in held_subjects and r not in held_resources for s,r,a in requests)
        assert all(r['budget_used']==r['query_number']==i+1 and r['selected_before_label'] for i,r in enumerate(trace))
        assert all(r['provenance']=='isolated_request_only_benchmark_label_service' and r['source_sha256']==job['source_sha256'] for r in trace)
        pair_checks=[]
        for stage in sorted(folder.glob('budget_*')):
            budget=int(stage.name.split('_')[1]);reports=[json.loads((stage/m/'learned/report.json').read_text()) for m in ['A','B']]
            matrices=[[(p['dictionary_sha256'],p['matrix_sha256']) for p in report['partitions']] for report in reports]
            assert matrices[0]==matrices[1]
            # Each prefix contains exactly that many received requests, once each.
            records=[json.loads(line) for line in (stage/'train.jsonl').read_text().splitlines()]
            added=[tuple(r[k] for k in ['subject','resource','action']) for r in records if r['provenance']=='isolated_request_only_benchmark_label_service']
            assert added==requests[:budget]
            pair_checks.append(dict(budget=budget,matched=True,requests_shared=True,prefix_matched=True))
        for response in folder.glob('batch_*/response/access_audit.json'):
            audit=json.loads(response.read_text());assert audit['blocked_reads']==[] and audit['only_requested_labels_returned']
        checks.append(dict(family=job['family'],split=job['split'],seed=job['seed'],strategy=job['strategy'],queries=len(trace),
            labels=dict(Counter(r['label'] for r in trace)),selection_reasons=dict(Counter(r['selection_reason'] for r in trace)),
            unique=True,heldout_intersections=0,provenance_verified=True,batch_matrix_checks=pair_checks))
    report=dict(status='matched',timelines=len(checks),query_labels=sum(c['queries'] for c in checks),
        paired_batch_matrix_checks=sum(len(c['batch_matrix_checks']) for c in checks),checks=checks)
    write_json(out/'query_audit.json',report);print(json.dumps({k:report[k] for k in ['status','timelines','query_labels','paired_batch_matrix_checks']}))


if __name__=='__main__':main()
