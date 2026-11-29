"""Census raw policy clauses; expose parser and hypothesis-language gaps."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.abac_parser import _comma_split, parse_abac_file

RELATION = re.compile(r'^(\w+)\s*(>=|<=|=|\]|\[|>)\s*(\w+)$')
OPS = {'=': 'eq', ']': 'contains', '[': 'elem_of', '>': 'superset', '>=': 'geq', '<=': 'leq'}
STATIC_CURRENT = re.compile(r'^\w+\s*\[\s*\{[^{}]*\}$')
STATIC_AUTHOR = re.compile(r'^\w+\s+(?:in|supseteqln)\s+\{.*\}$')


def census(entry):
    path = ROOT/entry['path']
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == entry['sha256'], f'Changed source {path}'
    lines = [line.strip() for line in raw.decode('utf-8-sig').splitlines() if line.strip() and not line.lstrip().startswith('#')]
    rules, relations, static_sizes, action_sizes = [], [], [], []
    unsupported, author_static = [], []
    compatible_rel, legacy_eligible, parenthesis_anomalies = 0, 0, 0
    for line in lines:
        if not line.startswith('rule('):
            continue
        parenthesis_anomalies += int(line.count('(') != line.count(')'))
        # Census the first complete rule expression. Preserve and report any
        # surplus closing parenthesis in upstream sources; do not repair data.
        parts = line[line.index('(')+1:line.index(')')].split(';')
        if len(parts) < 3 or any(p.strip() for p in parts[4:]):
            raise ValueError(f'Unexpected rule fields in {path}: {line}')
        guards = [token.strip() for field in parts[:2] for token in _comma_split(field) if token.strip()]
        actions = parts[2].strip()
        if not re.fullmatch(r'\{[^{}]+\}', actions):
            raise ValueError(f'Invalid action list in {path}')
        n_actions = len(actions[1:-1].split())
        constraints = []
        for token in _comma_split(parts[3] if len(parts) > 3 else ''):
            token = token.strip()
            if not token:
                continue
            match = RELATION.fullmatch(token)
            if not match:
                raise ValueError(f'Unsupported constraint in {path}: {token}')
            left, symbol, right = match.groups()
            constraints.append((left, OPS[symbol], right))
        for guard in guards:
            if STATIC_CURRENT.fullmatch(guard):
                continue
            if STATIC_AUTHOR.fullmatch(guard):
                author_static.append(guard)
            else:
                unsupported.append(guard)
        syntax_ok = all(STATIC_CURRENT.fullmatch(g) for g in guards)
        shape_ok = syntax_ok and bool(constraints) and len(constraints) <= 2 and len(guards) <= 2
        compatible_rel += int(shape_ok and all(op in {'eq', 'contains', 'elem_of', 'superset'} for _, op, _ in constraints))
        legacy_eligible += int(shape_ok and n_actions == 1 and all(op in {'eq', 'contains', 'elem_of'} for _, op, _ in constraints))
        rules.append(constraints)
        relations.extend(constraints)
        static_sizes.append(len(guards))
        action_sizes.append(n_actions)
    users = sum(line.startswith('userAttrib(') for line in lines)
    resources = sum(line.startswith('resourceAttrib(') for line in lines)
    operators = Counter(op for _, op, _ in relations)
    compatible = not unsupported and not author_static and not parenthesis_anomalies
    # Do not let the permissive parser silently turn author guards into true.
    if compatible:
        parsed_users, parsed_resources, parsed_rules = parse_abac_file(path)
        assert len(parsed_users) == users and len(parsed_resources) == resources and len(parsed_rules) == len(rules)
        assert sum(len(r.constraints) for r in parsed_rules) == len(relations)
        assert sum(len(r.sub_conds)+len(r.res_conds) for r in parsed_rules) == sum(static_sizes)
    return dict(**entry, users=users, resources=resources, rules=len(rules),
        relational_rules=sum(bool(r) for r in rules), constraint_atoms=len(relations),
        unique_relations=len(set(relations)), max_constraints=max(map(len, rules), default=0),
        max_static_guards=max(static_sizes, default=0), max_actions=max(action_sizes, default=0),
        **{op+'_atoms': operators[op] for op in OPS.values()},
        current_parser_compatible=compatible, author_static_clauses=len(author_static),
        source_rule_parenthesis_anomalies=parenthesis_anomalies,
        unsupported_static_clauses=len(unsupported),
        candidate_shape_compatible_rel_rules_with_action_split=compatible_rel,
        legacy_holdout_syntactically_eligible_rules=legacy_eligible,
        parser_gap_examples='; '.join(dict.fromkeys([*author_static, *unsupported]))[:400])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--registry', type=Path, default=ROOT/'datasets/benchmark_sources/registry.json')
    parser.add_argument('--output', type=Path, default=ROOT/'outputs/relational/benchmark_inventory_20261003')
    args = parser.parse_args()
    registry = json.loads(args.registry.read_text())
    rows = [census(entry) for entry in registry['datasets']]
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/'inventory.json').write_text(json.dumps(rows, indent=2)+'\n')
    with (args.output/'inventory.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=sorted({key for row in rows for key in row}))
        writer.writeheader(); writer.writerows(rows)
    lines = ['# Dataset census for relational mining', '',
        'Counts are from raw policy clauses, not mining outcomes. Parser-incompatible datasets are blocked until an adapter is validated. '
        'The legacy holdout count is a syntactic upper bound, before nonredundancy, support and observability checks.', '',
        '| Version | Users | Resources | Rules | Relational rules | Constraint atoms | eq / contains / elem_of / superset | Parser ready | Legacy eligible |',
        '|---|---:|---:|---:|---:|---:|---|---|---:|']
    for row in rows:
        if row['group'] == 'xu_stoller_scale':
            continue
        ops = ' / '.join(str(row[op+'_atoms']) for op in ['eq', 'contains', 'elem_of', 'superset'])
        lines.append(f'| {row["id"]} | {row["users"]} | {row["resources"]} | {row["rules"]} | '
                     f'{row["relational_rules"]} | {row["constraint_atoms"]} | {ops} | '
                     f'{row["current_parser_compatible"]} | {row["legacy_holdout_syntactically_eligible_rules"]} |')
    lines += ['', '## Author-provided scaling populations', '',
        '| Family | N | Supplied populations | Users min–max | Resources min–max |', '|---|---:|---:|---|---|']
    scaling = [r for r in rows if r['group'] == 'xu_stoller_scale']
    for family, size in sorted({(r['family'], r['size_parameter']) for r in scaling}):
        group = [r for r in scaling if r['family'] == family and r['size_parameter'] == size]
        lines.append(f'| {family} | {size} | {len(group)} | {min(r["users"] for r in group)}–{max(r["users"] for r in group)} | '
                     f'{min(r["resources"] for r in group)}–{max(r["resources"] for r in group)} |')
    lines += ['', '## Readiness gaps', '',
        '- Current parser supports ABAC-Lab bracket guards, not author `in`/`supseteqln` expressions; never mine author files with it unchanged.',
        '- Some supplied healthcare scaling files have an extra closing parenthesis in one rule. Census counts the first complete expression and reports the anomaly; raw files are preserved and adapter validation must resolve it.',
        '- Current legacy holdout selector excludes superset, multi-action rules and >2 guards. Turning on superset in the miner alone does not fix target selection.',
        '- Candidate grammar has <=2 relational atoms and <=2 scalar static guards. Workforce/Edocument contain longer rules; full-dataset recovery must retain these cases.',
        '- Sources from the same domain and their scaling populations are related variants, not independent domains.',
        '- eHospital_numeric is a local numeric extension, excluded from the primary corpus until numeric typing and a comparable baseline are validated.', '']
    (args.output/'report.md').write_text('\n'.join(lines)+'\n')
    print(f'Inventoried {len(rows)} versions; {len(scaling)} author scaling populations. '+str(args.output/'report.md'))


if __name__ == '__main__':
    main()
