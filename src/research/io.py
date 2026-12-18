"""Canonical interchange formats and logged source derivatives."""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from .model import Atom, Rule


def value_text(value):
    if isinstance(value, bool): return 'true' if value else 'false'
    if value is None: return 'null'
    if isinstance(value, (tuple, frozenset)):
        return '{' + ' '.join(value_text(v) for v in sorted(value, key=repr)) + '}'
    return str(value)


def abac_text(catalogue, rules):
    lines = []
    for kind, entities, id_key in [('userAttrib', catalogue.users, 'uid'), ('resourceAttrib', catalogue.resources, 'rid')]:
        for identity, attrs in sorted(entities.items()):
            rest = ', '.join(f'{name}={value_text(value)}' for name, value in sorted(attrs.items()) if name != id_key)
            lines.append(f'{kind}({identity}' + (', ' + rest if rest else '') + ')')
    for rule in rules:
        sides = {'subject': [], 'resource': []}; constraints = []
        for atom in rule.atoms:
            if atom.side == 'constraint':
                # Xu's parser does not accept '['. Its '<' evaluator uses a
                # singleton set for a scalar lhs, exactly preserving membership.
                symbol = {'eq':'=', 'contains':']', 'elem_of':'<', 'superset':'>', 'subset':'<', 'geq':'>=', 'leq':'<='}.get(atom.op)
                if symbol is None: raise ValueError(f'ABAC author format does not support {atom.op}')
                constraints.append(f'{atom.path} {symbol} {atom.other_path}')
            else:
                vals = atom.value
                op = atom.op
                if op == 'overlaps':
                    actuals = (catalogue.users if atom.side == 'subject' else catalogue.resources).values()
                    if any(isinstance(a.get(atom.path), frozenset) for a in actuals):
                        op = 'superset_any'; vals = tuple(frozenset({v}) for v in vals)
                    else: op = 'in'
                if op == 'contains_all': op = 'superset_any'; vals = (frozenset(vals),)
                token = 'supseteqln' if op == 'superset_any' else 'in' if op == 'in' else None
                if token is None: raise ValueError(f'ABAC author format does not support {op}')
                sides[atom.side].append(f'{atom.path} {token} {value_text(vals)}')
        lines.append('rule(' + '; '.join([', '.join(sides['subject']), ', '.join(sides['resource']),
                                         value_text(tuple(rule.actions)), ', '.join(constraints)]) + ')')
    for kind, attrs in [('unremovableUserAttribs', catalogue.required_subject),
                        ('unremovableResourceAttribs', catalogue.required_resource)]:
        if attrs: lines.append(f'{kind}(' + ', '.join(sorted(attrs)) + ')')
    return '\n'.join(lines) + '\n'


def json_value(value):
    if isinstance(value, frozenset): return {'set': [json_value(v) for v in sorted(value, key=repr)]}
    if isinstance(value, tuple): return [json_value(v) for v in value]
    return value


def rule_json(rule):
    return dict(rule_id=rule.rule_id, language=rule.language, actions=sorted(rule.actions),
                atoms=[dict(side=a.side, path=a.path, op=a.op, value=json_value(a.value),
                            other_path=a.other_path) for a in rule.atoms],
                patterns=rule.patterns, wsc=rule.wsc, uses_identity=rule.uses_identity)


def from_json_value(value):
    if isinstance(value,dict) and set(value)=={'set'}:
        return frozenset(from_json_value(v) for v in value['set'])
    if isinstance(value,list):return tuple(from_json_value(v) for v in value)
    return value


def rule_from_json(row):
    atoms=tuple(Atom(a['side'],a['path'],a['op'],from_json_value(a.get('value',[])),a.get('other_path','')) for a in row['atoms'])
    return Rule(atoms,frozenset(row['actions']),row['language'],tuple(tuple(p) for p in row.get('patterns',[])))


def prepare_source(dataset, source, folder):
    """Only declared syntax changes; leave the registry's raw input untouched."""
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    if dataset.catalogue.language == 'ABAC':
        text = abac_text(dataset.catalogue, dataset.reference_rules)
        path = folder/'canonical.abac'
    else:
        text = Path(source).read_text(encoding='utf-8-sig')
        for repair in dataset.repairs: text = text.replace(repair['before'], repair['after'])
        path = folder/'canonical.abac_txt'
    path.write_text(text)
    manifest = dict(source=str(source), source_sha256=dataset.source_sha256,
                    derived_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), repairs=dataset.repairs,
                    canonicalization='author_syntax_preserving_all_clauses',
                    rules=len(dataset.reference_rules), actions=dataset.catalogue.actions)
    manifest['semantic_profile']='xu_release_empty_string_set_token' if dataset.catalogue.abac_empty_set_compat else 'oral2_author'
    manifest['metadata']=dataset.metadata
    (folder/'derivative.json').write_text(json.dumps(manifest, indent=2)+'\n')
    return path
