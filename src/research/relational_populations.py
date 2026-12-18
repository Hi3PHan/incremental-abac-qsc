"""Typed population namespaces and public-graph merging, without truth inputs."""
from __future__ import annotations

import copy
import re

from .dtrm_rules import canonical_rule
from .model import Atom,Catalogue


def namespace_catalogue(catalogue,namespace):
    if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*',namespace):raise ValueError('invalid namespace')
    mapping={old:f'{namespace}__{node["__type__"]}__{index}' for index,(old,node) in enumerate(sorted(catalogue.nodes.items()))}
    nodes={}
    for old,node in catalogue.nodes.items():
        result=copy.deepcopy(node);result['id']=mapping[old]
        for field,(kind,multiplicity) in catalogue.fields(node['__type__']).items():
            if kind not in catalogue.schema or field not in node:continue
            value=node[field]
            if isinstance(value,frozenset):result[field]=frozenset(mapping[v] for v in value)
            elif value is not None:result[field]=mapping[value]
        nodes[mapping[old]]=result
    graph=Catalogue({mapping[i]:nodes[mapping[i]] for i in catalogue.users},
        {mapping[i]:nodes[mapping[i]] for i in catalogue.resources},catalogue.actions,nodes,copy.deepcopy(catalogue.schema),
        catalogue.language,catalogue.graph_version,catalogue.required_subject,catalogue.required_resource,catalogue.abac_empty_set_compat)
    return graph,mapping


def namespace_rules(rules,catalogue,mapping):
    """Evaluation/export utility; never called by a log learner."""
    output=[]
    for rule in rules:
        atoms=[]
        for atom in rule.atoms:
            if atom.side!='constraint' and atom.op!='isa' and atom.path.split('.')[-1] in {'id','uid','rid'}:
                # IDs absent from this graph stay impossible and cannot collide with namespaced IDs.
                def rename(v):
                    if isinstance(v,frozenset):return frozenset(rename(x) for x in v)
                    return mapping.get(v,'absent__'+str(v))
                atom=Atom(atom.side,atom.path,atom.op,tuple(rename(v) for v in atom.value),atom.other_path)
            atoms.append(atom)
        output.append(canonical_rule(atoms,rule.actions,rule.language))
    return tuple(output)


def merge_catalogues(graphs):
    if not graphs:raise ValueError('no populations')
    source=graphs[0];nodes={};users={};resources={}
    for graph in graphs:
        import json
        if json.dumps(graph.schema,sort_keys=True)!=json.dumps(source.schema,sort_keys=True) or graph.actions!=source.actions:
            raise ValueError('incompatible population schemas or actions')
        if set(nodes)&set(graph.nodes):raise ValueError('population namespaces overlap')
        nodes.update(graph.nodes);users.update(graph.users);resources.update(graph.resources)
    return Catalogue(users,resources,source.actions,nodes,copy.deepcopy(source.schema),source.language,'0')
