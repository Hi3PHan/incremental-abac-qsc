"""Paired experimental inputs. Reference policy stays in this evaluator harness."""
from copy import deepcopy
import hashlib
import json
import math
import random

from .evaluate import Evaluator, positions
from .model import Label, Observation

SEEDS = [101, 307, 809, 2027, 4093, 6151, 8209, 12289, 16381, 24593]
SCENARIOS = ['unchanged', 'grant', 'revoke', 'edge_add', 'edge_remove', 'mixed']
ARMS = ['legacy2', 'recompute', 'incremental', 'incremental_ewm',
        'incremental_feedback', 'incremental_reuse', 'incremental_compact']


def observations(e, bits, now=0, provenance='benchmark_acl'):
    return [Observation(e.permission(i), Label.PERMIT, Label.PERMIT, now,
                        e.catalogue.graph_version, provenance) for i in positions(bits)]


def sample_bits(bits, fraction, seed):
    source = list(positions(bits))
    selected = random.Random(seed).sample(source, min(len(source), math.ceil(len(source)*fraction)))
    return sum(1 << i for i in selected)


def graph_edit(catalogue, rng, fraction, mode):
    """Only declared object references; stable object/request domain throughout."""
    c = deepcopy(catalogue)
    references = []
    fields = []
    for identity, node in sorted(c.nodes.items()):
        for field, (target, multiplicity) in sorted(c.fields(node['__type__']).items()):
            if target not in c.schema: continue
            value = node.get(field)
            for ref in value if isinstance(value, frozenset) else (() if value is None else (value,)):
                references.append((identity, field, ref))
            fields.append((identity, field, target, multiplicity))
    if not fields:
        return c, [], dict(status='not_applicable', reason='no object graph', changed_edges=0)
    count = max(1, math.ceil(len(references)*fraction))
    edits=[]; changed=set()
    if mode == 'remove':
        eligible = [r for r in references if c.fields(c.nodes[r[0]]['__type__'])[r[1]][1] != 'one']
        rng.shuffle(eligible)
        for identity,field,ref in eligible[:count]:
            node=c.nodes[identity]; value=node[field]
            node[field]=value-{ref} if isinstance(value,frozenset) else None
            changed.add(field); edits.append(dict(operation='remove',source=identity,field=field,target=ref))
    else:
        rng.shuffle(fields)
        for identity,field,target,multiplicity in fields:
            node=c.nodes[identity]; current=node.get(field)
            valid=[i for i,n in sorted(c.nodes.items()) if target in c.ancestors(n['__type__']) and
                   (i not in current if isinstance(current,frozenset) else i != current)]
            if not valid: continue
            ref=rng.choice(valid)
            if multiplicity == 'many': node[field]=(current or frozenset()) | {ref}
            elif current is None: node[field]=ref
            else: continue  # additions never remove a required reference
            changed.add(field); edits.append(dict(operation='add',source=identity,field=field,target=ref))
            if len(edits) >= count: break
    for identities in (c.users,c.resources):
        for identity in identities: identities[identity]=c.nodes[identity]
    return c, sorted(changed), dict(status='applied' if edits else 'no_eligible_edges',
                                   requested_edges=count,reference_edges=len(references),
                                   achieved_edge_fraction=len(edits)/len(references) if references else None,
                                   changed_edges=len(edits),edits=edits)


def dynamic_tape(dataset, scenario, seed, requests=1000, edge_fraction=.05,batches=8,change_batches=(3,5,7)):
    """Eight immutable snapshots, event schedule and method-independent requests."""
    rng=random.Random(seed)
    c=deepcopy(dataset.catalogue); e=Evaluator(c); original=list(dataset.reference_rules)
    whole=e.policy(original)
    pool=[r for r in original if any(a.side=='constraint' for a in r.atoms) and
          whole & ~e.policy([other for other in original if other.key != r.key])]
    rng.shuffle(pool); selected=pool[:len(change_batches)]
    target=list(original)
    if scenario in {'grant','mixed'}:
        target=[r for r in target if r not in selected]
    tape=[]; event_number=0; epoch=0; previous_truth=None
    for batch in range(1,batches+1):
        event={}; changed_fields=[]
        if batch in set(change_batches):
            if scenario in {'grant','revoke'}:
                if event_number < len(selected):
                    rule=selected[event_number]
                    if scenario=='grant': target.append(rule)
                    else: target=[r for r in target if r.key != rule.key]
                    event=dict(operation=scenario,rule_id=rule.rule_id)
                else: event=dict(status='no_more_independent_relational_rules')
            elif scenario in {'edge_add','edge_remove','mixed'}:
                mode='remove' if scenario=='edge_remove' or (scenario=='mixed' and batch==5) else 'add'
                c,changed_fields,event=graph_edit(c,rng,edge_fraction,mode)
                if scenario=='mixed' and event_number < len(selected):
                    target.append(selected[event_number]); event['policy_add']=selected[event_number].rule_id
            event_number+=1
            if event and (event.get('policy_add') or event.get('status') not in {'not_applicable','no_eligible_edges','no_more_independent_relational_rules'}):
                epoch+=1
        c=deepcopy(c); c.graph_version=str(epoch); e=Evaluator(c)
        truth=e.policy(target)
        req=[rng.randrange(e.n) for _ in range(requests)] if e.n else []
        added=truth & ~(previous_truth if previous_truth is not None else truth)
        removed=(previous_truth if previous_truth is not None else truth) & ~truth
        tape.append(dict(batch=batch,catalogue=c,truth=truth,target=tuple(target),requests=req,
                         changed_fields=changed_fields,event=event,added=added,removed=removed))
        previous_truth=truth
    serial=[dict(batch=s['batch'],version=s['catalogue'].graph_version,event=s['event'],
                 requests=s['requests'],truth_sha256=hashlib.sha256(hex(s['truth']).encode()).hexdigest()) for s in tape]
    return tape, hashlib.sha256(json.dumps(serial,sort_keys=True).encode()).hexdigest(), serial
