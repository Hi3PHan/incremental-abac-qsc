"""Typed DTRM feature dictionaries generated exclusively from public catalogues.

ORAL constraints navigate object references, with common terminal object types.
The bounded Python generator is an integration variant pending the native
dictionary gate; the native audit remains a separate fixed-generator baseline.
"""
from __future__ import annotations
from collections import deque
from itertools import product
from .model import Atom, Rule, canonical_key_value


def path_specs(catalogue, kind, limit):
    """Return path -> (terminal type, multiplicity, optional, reference path)."""
    result = {}; states = [(kind, '', False, False)]
    for depth in range(limit):
        next_states = []
        for current, prefix, many, optional in states:
            result[prefix+'id'] = (current, many, optional, True)
            for field, (target, multiplicity) in sorted(catalogue.fields(current).items()):
                path = prefix + field
                m = many or multiplicity == 'many'; o = optional or multiplicity == 'optional'
                if target in catalogue.schema:
                    if depth + 1 < limit: next_states.append((target, path+'.', m, o))
                else:
                    result[path] = (target, m, o, False)
        states = next_states
    return result


def feature_cost(atom, language):
    return Rule((atom,), frozenset(), language).wsc


def reference_paths(catalogue,root,limit,extra_distance=0):
    """All shortest schema paths plus one self-loop, matching native bounds.

    Constraint navigation has its own total-length bound; it must not inherit
    the shorter unary-condition path bound.
    """
    distances={root:0};queue=deque([(root,'',False,False,0)]);result={}
    while queue:
        kind,prefix,many,optional,depth=queue.popleft()
        result[prefix+'id']=(kind,many,optional,True)
        if depth+2>limit:continue
        for field,(target,multiplicity) in sorted(catalogue.fields(kind).items()):
            if target not in catalogue.schema:continue
            following=prefix+field+'.';m=many or multiplicity=='many';o=optional or multiplicity=='optional'
            candidate=depth+1
            if target==kind:
                result[following+'id']=(target,m,o,True)
                # Native allows a self-loop once, without following it again.
                continue
            previous=distances.get(target)
            if previous is None:distances[target]=candidate;previous=candidate
            if candidate<=previous+extra_distance:
                queue.append((target,following,m,o,candidate))
    return result


def identity_atom(atom):
    return atom.side != 'constraint' and atom.path in {'id','uid','rid'}


def _distinct(values):
    return [v for _,v in sorted({repr(canonical_key_value(v)): v for v in values}.items())]


def generate_partition_features(evaluator, subject_type='', resource_type='', *, path_limit=3,
                                constraint_limit=6, max_features=20000, constraint_extra_distance=0):
    c=evaluator.catalogue; atoms=[]; specs={}; roots={}
    for side, kind in [('subject',subject_type),('resource',resource_type)]:
        entities=c.users if side=='subject' else c.resources
        roots[side]=[key for key,attrs in sorted(entities.items())
                     if c.language=='ABAC' or attrs['__type__']==kind]
        if c.language=='ORAL2':
            specs[side]=path_specs(c,kind,path_limit)
        else:
            specs[side]={path: ('flat',any(isinstance(attrs.get(path),frozenset) for attrs in entities.values()),False,False)
                         for path in sorted({p for attrs in entities.values() for p in attrs})}
        for path, (_,many,_,_) in specs[side].items():
            if path in {'id','uid','rid','__type__'}:continue
            values=[c.resolve(side,identity,path) for identity in roots[side]]
            if many:
                constants=_distinct(v for value in values if isinstance(value,frozenset) for v in value)
                atoms.extend(Atom(side,path,'contains_all',(v,)) for v in constants)
            else:
                constants=_distinct(v for v in values if v is not None)
                atoms.extend(Atom(side,path,'in',(v,)) for v in constants)
    constraint_specs=specs
    if c.language=='ORAL2':
        constraint_specs={'subject':reference_paths(c,subject_type,constraint_limit-1,constraint_extra_distance),
                          'resource':reference_paths(c,resource_type,constraint_limit-1,constraint_extra_distance)}
    for left,right in product(constraint_specs['subject'],constraint_specs['resource']):
        if '__type__' in {left,right}:continue
        ls,rs=constraint_specs['subject'][left],constraint_specs['resource'][right]
        if c.language=='ORAL2':
            if not (ls[3] and rs[3]):continue # native ORAL constraints end at object IDs
            if len(left.split('.'))+len(right.split('.'))>constraint_limit:continue
            if not set(c.ancestors(ls[0])) & set(c.ancestors(rs[0])):continue
        many_left,many_right=ls[1],rs[1]
        ops=(['eq','superset','subset'] if c.language=='ORAL2' else ['superset','subset']) if many_left and many_right else ['contains'] if many_left else ['elem_of'] if many_right else ['eq']
        for op in ops:atoms.append(Atom('constraint',left,op,other_path=right))
    atoms=sorted({a.key:a for a in atoms}.values(),key=lambda a:a.key)
    if len(atoms)>max_features:raise RuntimeError(f'explicit feature budget {max_features} exceeded: {len(atoms)}')
    return atoms


def dependencies(atom):
    fields=set(atom.path.split('.'))
    if atom.side=='constraint':fields.update(atom.other_path.split('.'))
    return frozenset(fields)


def potential_dependencies(catalogue,subject_type,resource_type,path_limit=3,constraint_limit=6):
    """Track schema paths even when all values were absent in the old snapshot."""
    if catalogue.language=='ABAC':
        return frozenset(name for entities in [catalogue.users,catalogue.resources]
                         for attrs in entities.values() for name in attrs)
    fields={'id'};seen=set();queue=deque((kind,0) for kind in [subject_type,resource_type])
    # Dependencies need field names, not every combinatorial path string.
    bound=max(path_limit,constraint_limit-1)
    while queue:
        kind,depth=queue.popleft()
        if (kind,depth) in seen:continue
        seen.add((kind,depth))
        for name,(target,_) in catalogue.fields(kind).items():
            fields.add(name)
            if target in catalogue.schema and depth+1<bound:queue.append((target,depth+1))
    return frozenset(fields)


def catalogue_signature(catalogue):
    """Separate shape/schema from data, for domain change fallback detection."""
    return (tuple(sorted(catalogue.users)),tuple(sorted(catalogue.resources)),catalogue.actions,
            repr(catalogue.schema),catalogue.language,
            tuple((k,v.get('__type__')) for k,v in sorted(catalogue.users.items())),
            tuple((k,v.get('__type__')) for k,v in sorted(catalogue.resources.items())),
            catalogue.required_subject,catalogue.required_resource,catalogue.abac_empty_set_compat,
            tuple(tuple(sorted((name,any(isinstance(a.get(name),frozenset) for a in entities.values()))
                               for name in {name for a in entities.values() for name in a}))
                  for entities in [catalogue.users,catalogue.resources]) if catalogue.language=='ABAC' else ())
