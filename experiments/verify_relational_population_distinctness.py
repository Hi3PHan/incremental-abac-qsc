"""Prove public populations differ by more than type-preserving ID renaming."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.research.log_adapter import load_catalogue,file_hash
from experiments.run_relational_log_ab import write_json


def fingerprint(graph):
    signature=[]
    for node in graph.nodes.values():
        primitives=[];references=[]
        for field,(kind,multiplicity) in sorted(graph.fields(node['__type__']).items()):
            value=node.get(field)
            if kind in graph.schema:
                destinations=value if isinstance(value,frozenset) else (() if value is None else (value,))
                references.append((field,tuple(sorted(Counter(graph.nodes[v]['__type__'] for v in destinations).items()))))
            else:primitives.append((field,repr(value)))
        signature.append((node['__type__'],tuple(primitives),tuple(references)))
    return hashlib.sha256(repr(sorted(signature)).encode()).hexdigest()


def main():
    ap=argparse.ArgumentParser();ap.add_argument('campaign',type=Path);args=ap.parse_args();folder=args.campaign.resolve();checks=[]
    for family in ['eWorkforce','e-doc']:
        rows=[]
        for replica in range(3):
            path=folder/'data'/family/f'population_{replica}.json';graph=load_catalogue(path)
            rows.append(dict(replica=replica,nodes=len(graph.nodes),subjects=len(graph.users),resources=len(graph.resources),
                universe=len(graph.users)*len(graph.resources)*len(graph.actions),public_graph_sha256=file_hash(path),
                ID_invariant_type_primitive_degree_fingerprint=fingerprint(graph)))
        if len({r['ID_invariant_type_primitive_degree_fingerprint'] for r in rows})!=3:
            raise ValueError('fingerprint does not establish distinctness; stronger graph comparison is required')
        checks.append(dict(family=family,populations=rows,all_distinct_without_ID_names=True,
            proof='Different ID-invariant type/primitive/reference-degree multisets rule out mere type-preserving ID renaming.',
            verification_code_sha256=file_hash(Path(__file__))))
    write_json(folder/'population_distinctness.json',checks);print('both families: three populations differ beyond ID names')


if __name__=='__main__':main()
