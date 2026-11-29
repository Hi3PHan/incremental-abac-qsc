"""Mine confirmed JSONL evidence using the strict, reference-isolated flow."""
import argparse
import json
from pathlib import Path
from .parser import parse
from .flow import ResearchFlow
from .model import Label,Observation
from .io import rule_json,rule_from_json


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--catalogue',type=Path,required=True)
    ap.add_argument('--evidence',type=Path,required=True)
    ap.add_argument('--backend',choices=['bottomup','iyer','dtrm'],default='bottomup')
    ap.add_argument('--deployed',type=Path);ap.add_argument('--now',type=int,default=0)
    ap.add_argument('--complete-acl',action='store_true');ap.add_argument('--path-length',type=int)
    ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    dataset=parse(args.catalogue)
    flow=ResearchFlow(dataset.catalogue,backend=args.backend,complete_acl=args.complete_acl,path_length=args.path_length)
    if args.deployed:flow.deployed=tuple(rule_from_json(r) for r in json.loads(args.deployed.read_text()))
    obs=[]
    for line in args.evidence.read_text().splitlines():
        if not line.strip():continue
        row=json.loads(line)
        obs.append(Observation(tuple(row['permission']),Label(row.get('observed_decision','UNKNOWN')),
            Label(row.get('confirmed_label','UNKNOWN')),row.get('timestamp',0),row.get('graph_version','0'),row.get('provenance','unconfirmed')))
    flow.fit(obs,args.now);proposals=flow.propose()
    output=dict(mined_rules=[rule_json(r) for r in flow.miner.rules],proposals=[dict(operation=p.operation,
        rule=rule_json(p.rule) if p.rule else None,previous=rule_json(p.previous) if p.previous else None) for p in proposals],
        stats=flow.miner.stats,ranking=flow.ranking_details,source_sha256=dataset.source_sha256)
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(output,indent=2)+'\n')
    if hasattr(flow.miner,'artifacts'):
        args.output.with_suffix('.trees.json').write_text(json.dumps(flow.miner.artifacts,indent=2)+'\n')
    print(f'Mined {len(flow.miner.rules)} rules, proposed {len(proposals)} changes: {args.output}')

if __name__=='__main__':main()
