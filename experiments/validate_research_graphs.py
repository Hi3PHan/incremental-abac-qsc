"""Prove the schema-only graph derivative preserves object data and native ACL."""
import argparse
import ast
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.validate_research_sources import entries,semantic_fingerprint
from src.research.graph import system_edges
from src.research.parser import parse
from src.research.evaluate import Evaluator,metrics


def reconstruct(catalogue,edges):
    """Read only schema, request-role IDs and edges; never consult original attrs."""
    kinds={};attributes={}
    for source,label,target in edges:
        if label.startswith('type:'):kinds.setdefault(source,set()).add(label[5:])
        elif label.startswith('ref:'):attributes.setdefault((source,label[4:]),set()).add(target)
        elif label.startswith('value:'):
            _,field,value=label.split(':',2)
            attributes.setdefault((source,field),set()).add(ast.literal_eval(value))
    nodes={}
    for identity,types in kinds.items():
        kind=max(sorted(types),key=lambda k:len(catalogue.ancestors(k)))
        node=dict(id=identity,__type__=kind)
        for field,(_,multiplicity) in catalogue.fields(kind).items():
            values=attributes.get((identity,field),set())
            if multiplicity=='many':node[field]=frozenset(values)
            elif len(values)>1:raise ValueError('scalar graph field has multiple values')
            else:node[field]=next(iter(values),None)
        nodes[identity]=node
    result=deepcopy(catalogue);result.nodes=nodes
    result.users={i:nodes[i] for i in catalogue.users};result.resources={i:nodes[i] for i in catalogue.resources}
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--resume',action='store_true');args=ap.parse_args()
    output=ROOT/'outputs/research/graph_validation';output.mkdir(parents=True,exist_ok=True)
    graph_sha=hashlib.sha256((ROOT/'src/research/graph.py').read_bytes()+Path(__file__).read_bytes()).hexdigest()
    rows=[]
    for entry in entries():
        if entry.get('language')!='ORAL2':continue
        folder=ROOT/'outputs/research/source_validation'/entry['id'];validation=json.loads((folder/'validation.json').read_text())
        if validation['status']!='validated' or validation['semantic_sha256']!=semantic_fingerprint():
            raise ValueError('strict/native source gate must pass first')
        report=output/(entry['id']+'.json')
        if args.resume and report.exists():
            previous=json.loads(report.read_text())
            if previous.get('source_sha256')==entry['sha256'] and previous.get('graph_sha256')==graph_sha and previous.get('semantic_sha256')==semantic_fingerprint() and previous['status']=='validated':
                rows.append(previous);continue
        row=dict(dataset=entry['id'],source_sha256=entry['sha256'],graph_sha256=graph_sha,semantic_sha256=semantic_fingerprint())
        try:
            source=ROOT/entry['path']
            if hashlib.sha256(source.read_bytes()).hexdigest()!=entry['sha256']:raise ValueError('raw source SHA mismatch')
            dataset=parse(source);edges=system_edges(dataset.catalogue)
            if '@scope' in dataset.catalogue.nodes:raise ValueError('reserved derivative node collides with source ID')
            recovered=reconstruct(dataset.catalogue,edges)
            if set(recovered.nodes)!=set(dataset.catalogue.nodes):raise ValueError('graph lost object IDs')
            e=Evaluator(recovered)
            native=e.permission_bits(tuple(line.split('\t')) for line in (folder/'author/permissions.tsv').read_text().splitlines())
            predicted=e.policy(dataset.reference_rules)
            if native!=predicted:raise ValueError('graph round-trip changed native authorization relation')
            row.update(status='validated',nodes=len(recovered.nodes),edges=len(edges),permissions=native.bit_count(),
                       acl_agreement=metrics(predicted,native),proof='schema_and_edges_roundtrip_then_native_acl',
                       path_language_expressibility='separate_bounded_mining_measure_not_guaranteed')
        except Exception as exc:row.update(status='failed',error=f'{type(exc).__name__}: {exc}')
        report.write_text(json.dumps(row,indent=2)+'\n');rows.append(row)
    (output/'validation.json').write_text(json.dumps(rows,indent=2)+'\n')
    failed=[r for r in rows if r['status']!='validated']
    print(f'Graph data/ACL preserved: {len(rows)-len(failed)}/{len(rows)}; {len(failed)} failures',flush=True)
    for row in failed:print(row['dataset'],row['error'],flush=True)
    return bool(failed)

if __name__=='__main__':raise SystemExit(main())
