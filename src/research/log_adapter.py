"""Policy-free ORAL2 catalogues and explicitly scoped access-log evidence."""
from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

from .io import json_value, from_json_value
from .model import Catalogue, Label, Observation


def catalogue_document(catalogue):
    """Export public data only; no policy, entitlement or truth parameter."""
    if catalogue.language != 'ORAL2':
        raise ValueError('ReBAC input requires ORAL2 object references, not flat ABAC')
    return dict(format='rebac-catalogue-v1', graph_version=catalogue.graph_version,
                schema=catalogue.schema, nodes={i: {k: json_value(v) for k, v in n.items()}
                                               for i, n in catalogue.nodes.items()},
                subjects=sorted(catalogue.users), resources=sorted(catalogue.resources),
                actions=list(catalogue.actions))


def catalogue_from_document(data):
    keys={'format','graph_version','schema','nodes','subjects','resources','actions'}
    if set(data) != keys or data['format'] != 'rebac-catalogue-v1':
        raise ValueError('catalogue must contain only the documented policy-free fields')
    schema=data['schema']; nodes={i: {k: from_json_value(v) for k,v in n.items()}
                                 for i,n in data['nodes'].items()}
    for name in ['subjects','resources','actions']:
        values=data[name]
        if not isinstance(values,list) or any(not isinstance(v,str) or not v for v in values):
            raise ValueError(f'{name} must be an explicit list of nonempty identifiers')
        if len(values)!=len(set(values)):raise ValueError(f'duplicate {name}')
    if not data['actions']:raise ValueError('empty action catalogue')
    if not isinstance(data['graph_version'],str) or not data['graph_version']:
        raise ValueError('graph_version must be a nonempty string')
    if not set(data['subjects']+data['resources'])<=nodes.keys():
        raise ValueError('unknown subject/resource object')
    c=Catalogue({i:nodes[i] for i in data['subjects']},{i:nodes[i] for i in data['resources']},
                tuple(data['actions']),nodes,schema,'ORAL2',data['graph_version'])
    for kind,spec in schema.items():
        if set(spec)-{'parent','fields'} or 'fields' not in spec:raise ValueError('invalid class schema')
        c.ancestors(kind)
        for field,(target,multiplicity) in c.fields(kind).items():
            if field in {'id','__type__'} or multiplicity not in {'one','optional','many'}:
                raise ValueError('invalid field schema')
            if target not in schema and target not in {'String','Boolean','Integer','Real'}:
                raise ValueError('unknown field type')
    for identity,node in nodes.items():
        if node.get('id')!=identity or node.get('__type__') not in schema:
            raise ValueError('invalid object identity/type')
        fields=c.fields(node['__type__'])
        if set(node)-set(fields)-{'id','__type__'}:raise ValueError('undeclared object field')
        for field,(target,multiplicity) in fields.items():
            value=node.get(field)
            # Source ORAL optional/null fields retain their existing semantics.
            if value is None:
                if multiplicity=='one':raise ValueError(f'missing required field: {identity}.{field}')
                continue
            if (multiplicity=='many')!=isinstance(value,frozenset):
                raise ValueError('field multiplicity mismatch')
            values=value if isinstance(value,frozenset) else (value,)
            for item in values:
                if target in schema:
                    if item not in nodes or target not in c.ancestors(nodes[item]['__type__']):
                        raise ValueError(f'invalid reference: {identity}.{field}')
                elif target=='Boolean' and type(item) is not bool:
                    raise ValueError('invalid Boolean field')
                elif target=='String' and type(item) is not str:
                    raise ValueError('invalid String field')
                elif target=='Integer' and type(item) is not int:
                    raise ValueError('invalid Integer field')
                elif target=='Real' and type(item) not in {int,float}:
                    raise ValueError('invalid Real field')
    return c


def load_catalogue(path):
    return catalogue_from_document(json.loads(Path(path).read_text()))


@dataclass(frozen=True)
class LogEvent:
    permission: tuple[str,str,str]
    timestamp: int
    graph_version: str
    policy_epoch: str
    decision: Label
    confirmed_label: Label
    provenance: str


def event_from_row(row, *, authoritative_decisions=False):
    required={'subject','resource','action','timestamp','graph_version','policy_epoch','decision'}
    allowed=required|{'confirmed_label','provenance'}
    if not required<=set(row) or set(row)-allowed:
        raise ValueError('log fields differ from the documented event schema')
    for key in ['subject','resource','action','graph_version','policy_epoch']:
        if not isinstance(row[key],str) or not row[key].strip():raise ValueError(f'invalid {key}')
    raw=row['timestamp']
    if isinstance(raw,bool) or (not isinstance(raw,int) and not (isinstance(raw,str) and raw.isdecimal())):
        raise ValueError('timestamp must be a nonnegative integer, in one declared time unit')
    timestamp=int(raw)
    if timestamp<0:raise ValueError('negative timestamp')
    decision=Label(row['decision'])
    confirmed=Label(row.get('confirmed_label') or 'UNKNOWN')
    provenance=row.get('provenance') or ''
    if authoritative_decisions and confirmed==Label.UNKNOWN:
        confirmed=decision
        provenance=provenance or 'authoritative_access_log'
    if confirmed!=Label.UNKNOWN and not provenance:
        raise ValueError('confirmed labels require provenance')
    return LogEvent(tuple(row[k] for k in ['subject','resource','action']),timestamp,
                    row['graph_version'],row['policy_epoch'],decision,confirmed,provenance or 'observed_log')


def read_log(path, *, authoritative_decisions=False):
    path=Path(path)
    if path.suffix.lower()=='.csv':
        with path.open(newline='') as stream:
            reader=csv.DictReader(stream)
            if len(reader.fieldnames or [])!=len(set(reader.fieldnames or [])):
                raise ValueError('duplicate CSV columns')
            rows=list(reader)
    elif path.suffix.lower()=='.jsonl':
        rows=[json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    else:raise ValueError('log must be CSV or JSONL')
    return [event_from_row(r,authoritative_decisions=authoritative_decisions) for r in rows]


def scoped_observations(events, catalogue, *, policy_epoch, as_of, valid_from=0):
    """Select one explicit snapshot; no latest-label-wins conflict resolution."""
    if type(as_of) is not int or type(valid_from) is not int or not 0<=valid_from<=as_of:
        raise ValueError('invalid snapshot time interval')
    if not isinstance(policy_epoch,str) or not policy_epoch:raise ValueError('policy_epoch required')
    selected={}; counts=dict(input_events=0,foreign_snapshot_events=0,future_events=0,
                              historical_events=0,duplicate_events=0)
    for event in events:
        counts['input_events']+=1
        if event.timestamp>as_of:counts['future_events']+=1;continue
        if event.graph_version!=catalogue.graph_version or event.policy_epoch!=policy_epoch:
            counts['foreign_snapshot_events']+=1;continue
        if event.timestamp<valid_from:counts['historical_events']+=1;continue
        s,r,a=event.permission
        if s not in catalogue.users or r not in catalogue.resources or a not in catalogue.actions:
            raise ValueError(f'unknown request endpoint/action: {event.permission}')
        old=selected.get(event.permission)
        if old:
            counts['duplicate_events']+=1
            if (old.confirmed_label!=Label.UNKNOWN and event.confirmed_label!=Label.UNKNOWN
                    and old.confirmed_label!=event.confirmed_label):
                raise ValueError('conflicting confirmed labels within the same graph/policy snapshot')
            if old.confirmed_label!=Label.UNKNOWN and event.confirmed_label==Label.UNKNOWN:continue
            if old.confirmed_label==event.confirmed_label and old.timestamp>event.timestamp:continue
        selected[event.permission]=event
    obs=[Observation(e.permission,e.decision,e.confirmed_label,e.timestamp,e.graph_version,e.provenance)
         for _,e in sorted(selected.items())]
    counts.update(unique_requests=len(obs),positive_labels=sum(o.confirmed_label==Label.PERMIT for o in obs),
                  negative_labels=sum(o.confirmed_label==Label.DENY for o in obs),
                  unconfirmed_requests=sum(o.confirmed_label==Label.UNKNOWN for o in obs))
    return obs,counts


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
