"""Strict ABAC-Lab, Xu-Stoller and ORAL2 adapters. Never discard clauses."""
from __future__ import annotations

import hashlib
from pathlib import Path
import re
from .model import Atom, Catalogue, Dataset, Rule


class ParseError(ValueError):
    pass


def split_top(text: str, separator=","):
    depth = 0
    start = 0
    out = []
    for i, char in enumerate(text):
        if char == '{':
            depth += 1
        elif char == '}':
            depth -= 1
        if depth < 0:
            raise ParseError("unbalanced set expression")
        if depth == 0 and char == separator:
            out.append(text[start:i].strip()); start = i + 1
    if depth:
        raise ParseError("unbalanced set expression")
    out.append(text[start:].strip())
    return out


def values(text, boolean=False):
    text = text.strip()
    if not (text.startswith('{') and text.endswith('}')):
        raise ParseError(f"expected set: {text}")
    inner = text[1:-1].strip()
    if '{' in inner:
        pieces = re.findall(r'\{[^{}]*\}', inner)
        rest = re.sub(r'\{[^{}]*\}', '', inner).replace(',', '').strip()
        if rest:
            raise ParseError("malformed nested set")
        return tuple(frozenset(values(p, boolean)) for p in pieces)
    tokens = inner.replace(',', ' ').split()
    if boolean:
        if any(t not in {'true', 'false'} for t in tokens):
            raise ParseError("invalid Boolean value")
        return tuple(t == 'true' for t in tokens)
    return tuple(tokens)


def scalar(text, kind=None):
    if text == 'null':
        return None
    if kind == 'Boolean':
        if text not in {'true', 'false'}:
            raise ParseError(f"invalid Boolean: {text}")
        return text == 'true'
    return text


def expression(line, repairs, line_number, allow_repairs):
    match = re.fullmatch(r'(\w+)\((.*)\)(\)*)', line)
    if not match:
        raise ParseError(f"line {line_number}: malformed expression")
    kind, inner, trailing = match.groups()
    # Greedy matching puts redundant closing parentheses into inner.
    redundant = len(inner) - len(inner.rstrip(')'))
    if trailing or redundant:
        if not allow_repairs or kind != 'rule':
            raise ParseError(f"line {line_number}: extra closing parenthesis")
        repairs.append(dict(line=line_number, before=line, after=f'{kind}({inner.rstrip(")")})',
                            reason='surplus closing parenthesis in supplied source'))
        inner = inner.rstrip(')')
    return kind, inner


def static_atoms(text, side, catalogue=None, kind=None):
    if not text.strip():
        return []
    tokens = text.split(' and ') if catalogue else split_top(text)
    out = []
    for token in tokens:
        negated = token.strip().endswith('(!=)')
        token = token.strip().removesuffix('(!=)').strip()
        m = re.fullmatch(r'([\w.]+)\s*(\[|in|contains|supseteqln|supseteq|=|!=)\s*(\{.*\})', token)
        if not m:
            raise ParseError(f"unsupported static condition: {token}")
        path, op, raw = m.groups()
        boolean = False
        if catalogue:
            current = kind
            for segment in path.split('.'):
                if segment == 'id':
                    target = 'String'
                else:
                    spec = catalogue.fields(current).get(segment)
                    if spec is None:
                        raise ParseError(f"unknown path {kind}.{path}")
                    target = spec[0]
                current = target if target in catalogue.schema else current
            boolean = target == 'Boolean'
        op = {'[': 'overlaps', '=': 'in', '!=': 'not_in', 'supseteqln': 'superset_any',
              'supseteq': 'contains_all', 'contains': 'contains_all'}.get(op, op)
        vals = values(raw, boolean)
        if op == 'superset_any' and any(not isinstance(v, frozenset) for v in vals):
            raise ParseError("supseteqln requires a set of sets")
        if op != 'superset_any' and any(isinstance(v, frozenset) for v in vals):
            raise ParseError("unexpected nested condition values")
        out.append(Atom(side, path, 'not_' + op if negated else op, vals))
    return out


def constraints(text, oral=False):
    if not text.strip():
        return []
    out = []
    for token in (text.split(' and ') if oral else split_top(text)):
        negated = token.strip().endswith('(!=)')
        token = token.strip().removesuffix('(!=)').strip()
        m = re.fullmatch(r'([\w.]+)\s*(supseteq|supseteqln|subseteq|contains|in|!=|>=|<=|=|\]|\[|>|<)\s*([\w.]+)', token.strip())
        if not m:
            raise ParseError(f"unsupported relational constraint: {token}")
        left, op, right = m.groups()
        op = {'=': 'eq', '!=': 'neq', ']': 'contains', '[': 'elem_of', '>': 'superset',
              'in': 'elem_of', 'supseteq': 'superset', 'subseteq': 'subset', '<': 'subset',
              '>=': 'geq', '<=': 'leq'}.get(op, op)
        if op == 'supseteqln':
            raise ParseError("supseteqln is not a cross-attribute operator")
        out.append(Atom('constraint', left, 'not_' + op if negated else op, other_path=right))
    return out


def validate_path(catalogue,side,path,kind=None):
    if catalogue.language=='ABAC':
        # Xu datasets have an implicit schema. A declared condition may refer
        # to an attribute missing on every member of a generated population.
        if not re.fullmatch(r'\w+',path):raise ParseError(f'non-flat ABAC path {path}')
        return
    current=kind;segments=path.split('.')
    for index,segment in enumerate(segments):
        if segment=='id' and index==len(segments)-1:return
        if current not in catalogue.schema:raise ParseError(f'non-object intermediate path {kind}.{path}')
        spec=catalogue.fields(current).get(segment)
        if spec is None:raise ParseError(f'unknown path {kind}.{path}')
        current=spec[0]
    if current in catalogue.schema:raise ParseError(f'object reference path must end in id: {kind}.{path}')


def parse(path: str | Path, *, allow_source_repairs=False) -> Dataset:
    raw = Path(path).read_bytes()
    text = raw.decode('utf-8-sig')
    repairs = []
    metadata={}
    records = []
    for number, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        if re.fullmatch(r'seedString\s*=\s*[+-]?\d+', line):
            if 'seedString' in metadata:raise ParseError('duplicate seedString metadata')
            metadata['seedString']=int(line.split('=')[1].strip())
            continue
        kind, inner = expression(line, repairs, number, allow_source_repairs)
        records.append((kind, inner, number))
    oral = any(kind == 'class' for kind, _, _ in records)
    schema, nodes, users, resources = {}, {}, {}, {}
    required = {'subject': set(), 'resource': set()}
    rule_records = []
    for kind, inner, number in records:
        if kind == 'class' and oral:
            parts = inner.split(';')
            name = parts[0].strip()
            if name in schema:
                raise ParseError(f"duplicate class {name}")
            parent = parts[1].strip() if len(parts) > 1 else ''
            fields = {}
            for item in parts[2:]:
                item = item.strip()
                if not item:
                    continue
                m = re.fullmatch(r'(\w+)\s*:\s*(\w+)([?*]?)', item)
                if not m:
                    raise ParseError(f"invalid class field {item}")
                field, target, multiplicity = m.groups()
                if field in fields:raise ParseError(f'duplicate class field {name}.{field}')
                fields[field] = (target, {'*': 'many', '?': 'optional', '': 'one'}[multiplicity])
            schema[name] = dict(parent=parent, fields=fields)
        elif kind == 'rule':
            rule_records.append(inner)
        elif kind in {'unremovableUserAttribs', 'unremovableResourceAttribs'} and not oral:
            required['subject' if kind == 'unremovableUserAttribs' else 'resource'].update(split_top(inner))
        elif kind in {'userAttrib', 'resourceAttrib'} and not oral:
            parts = split_top(inner)
            identity = parts[0]
            attrs = {'uid' if kind == 'userAttrib' else 'rid': identity}
            for token in parts[1:]:
                m = re.fullmatch(r'(\w+)\s*=\s*(.*)', token)
                if not m:
                    raise ParseError(f"malformed attribute {token}")
                key, value = m.groups()
                if key in attrs:
                    raise ParseError(f"duplicate attribute {key}")
                attrs[key] = frozenset(values(value)) if value.startswith('{') else scalar(value)
            dest = users if kind == 'userAttrib' else resources
            if identity in dest:
                raise ParseError(f"duplicate entity {identity}")
            dest[identity] = attrs
        elif kind != 'object' or not oral:
            raise ParseError(f"line {number}: unknown record {kind}")
    catalogue = Catalogue(users, resources, (), nodes, schema, 'ORAL2' if oral else 'ABAC',
                          required_subject=frozenset(required['subject']),
                          required_resource=frozenset(required['resource']),abac_empty_set_compat=not oral)
    if oral:
        for name, spec in schema.items():
            if spec['parent'] and spec['parent'] not in schema:
                raise ParseError(f"unknown parent {spec['parent']}")
            catalogue.ancestors(name)
        for record, inner, number in records:
            if record != 'object':
                continue
            parts = inner.split(';'); kind = parts[0].strip()
            if kind not in schema:
                raise ParseError(f"unknown object class {kind}")
            attrs = {'__type__': kind}
            specs = catalogue.fields(kind)
            for token in parts[1:]:
                m = re.fullmatch(r'(\w+)\s*=\s*(.*)', token.strip())
                if not m:
                    raise ParseError(f"malformed object field {token}")
                key, value = m.groups()
                if key != 'id' and key not in specs:
                    raise ParseError(f"unknown field {kind}.{key}")
                target = specs.get(key, ('String', 'one'))[0]
                if key in attrs:
                    raise ParseError(f"duplicate field {kind}.{key}")
                attrs[key] = (frozenset(values(value, target == 'Boolean')) if value.startswith('{')
                              else scalar(value, target))
            if 'id' not in attrs or attrs['id'] in nodes:
                raise ParseError("missing/duplicate object id")
            nodes[attrs['id']] = attrs
        for node in nodes.values():
            for name, (target, multiplicity) in catalogue.fields(node['__type__']).items():
                actual = node.get(name)
                if actual is None:
                    continue  # incomplete data remains missing, never filled
                if (multiplicity == 'many') != isinstance(actual, frozenset):
                    raise ParseError(f"multiplicity mismatch: {node['id']}.{name}")
                if target in schema:
                    refs = actual if isinstance(actual, frozenset) else (actual,)
                    for ref in refs:
                        if ref not in nodes or target not in catalogue.ancestors(nodes[ref]['__type__']):
                            raise ParseError(f"invalid reference {node['id']}.{name} -> {ref}")
    rules = []
    subject_types, resource_types, actions = set(), set(), set()
    for inner in rule_records:
        parts = inner.split(';')
        if not oral and len(parts)==5 and re.fullmatch(r'\w+',parts[0].strip()):
            metadata.setdefault('rule_names',[]).append(parts[0].strip())
            parts=parts[1:]
        while parts and not parts[-1].strip():
            parts.pop()
        if oral:
            if len(parts) != 6:
                raise ParseError(f"expected six ORAL fields: {inner}")
            st, sc, rt, rc, cs, ac = map(str.strip, parts)
            if st not in schema or rt not in schema:
                raise ParseError("unknown rule type")
            subject_types.add(st); resource_types.add(rt)
            atoms = [Atom('subject', '__type__', 'isa', (st,)), Atom('resource', '__type__', 'isa', (rt,))]
            atoms += static_atoms(sc, 'subject', catalogue, st) + static_atoms(rc, 'resource', catalogue, rt)
            atoms += constraints(cs, True)
        else:
            if len(parts) not in {3, 4}:
                raise ParseError(f"expected four ABAC fields: {inner}")
            sc, rc, ac = parts[:3]; cs = parts[3] if len(parts) == 4 else ''
            cross = constraints(cs)
            # The author's '<' uses singleton sets for scalar user attributes.
            # Normalize that accepted representation to scalar membership.
            cross = [Atom(a.side, a.path, 'elem_of', other_path=a.other_path)
                     if a.op == 'subset' and any(a.path in u and not isinstance(u[a.path], frozenset)
                                                for u in users.values()) else a for a in cross]
            atoms = static_atoms(sc, 'subject') + static_atoms(rc, 'resource') + cross
            # Released Xu parsers split the empty text in {} into one "" token.
            # Encode constants explicitly so native in-memory exports can still
            # distinguish a genuine empty set from that source-format token.
            atoms=[Atom(a.side,a.path,a.op,
                        tuple(frozenset({''}) if isinstance(v,frozenset) and not v else v for v in a.value)
                        if a.op=='superset_any' else (('',) if a.op=='in' and not a.value else a.value),a.other_path)
                   for a in atoms]
        for atom in atoms:
            if atom.op=='isa':continue
            if atom.side=='constraint':
                validate_path(catalogue,'subject',atom.path,st if oral else None)
                validate_path(catalogue,'resource',atom.other_path,rt if oral else None)
            else:validate_path(catalogue,atom.side,atom.path,(st if atom.side=='subject' else rt) if oral else None)
        acts = frozenset(values(ac))
        if not acts:
            raise ParseError("rule has no actions")
        actions.update(acts)
        rules.append(Rule(tuple(sorted(atoms, key=lambda a: a.key)), acts, catalogue.language))
    if not rules:
        raise ParseError("dataset has no reference rules")
    if oral:
        # This is the author benchmark's request-role definition, not a learned feature.
        users.update({i: n for i, n in nodes.items() if subject_types.intersection(catalogue.ancestors(n['__type__']))})
        resources.update({i: n for i, n in nodes.items() if resource_types.intersection(catalogue.ancestors(n['__type__']))})
    catalogue.actions = tuple(sorted(actions))
    return Dataset(catalogue, tuple(rules), hashlib.sha256(raw).hexdigest(), tuple(repairs),metadata)
