import hashlib

import pytest

from experiments import inventory_relational_datasets as inventory


def source(tmp_path, text):
    path = tmp_path/'policy.abac'
    data = text.encode()
    path.write_bytes(data)
    return {'id': 'fixture', 'path': str(path), 'sha256': hashlib.sha256(data).hexdigest()}


def test_inventory_counts_superset_and_does_not_mark_it_legacy_eligible(tmp_path):
    entry = source(tmp_path, '''userAttrib(u1, projects={p1}, expertise={design})
resourceAttrib(r1, project=p1, expertise={design}, type=task)
rule(; type [ {task}; {read request}; projects ] project, expertise > expertise)
''')
    row = inventory.census(entry)
    assert row['rules'] == row['relational_rules'] == 1
    assert row['constraint_atoms'] == row['max_constraints'] == 2
    assert row['contains_atoms'] == row['superset_atoms'] == 1
    assert row['max_actions'] == 2
    assert row['current_parser_compatible']
    assert row['candidate_shape_compatible_rel_rules_with_action_split'] == 1
    assert row['legacy_holdout_syntactically_eligible_rules'] == 0


def test_author_guards_block_the_permissive_parser(tmp_path, monkeypatch):
    entry = source(tmp_path, '''userAttrib(u, department=d, roles={manager})
resourceAttrib(r, department=d, type=budget)
rule(roles supseteqln {{manager}}; type in {budget}; {read}; department=department)
''')
    def unsafe_parser(_):
        pytest.fail('Author syntax must not enter the current permissive parser')
    monkeypatch.setattr(inventory, 'parse_abac_file', unsafe_parser)
    row = inventory.census(entry)
    assert row['author_static_clauses'] == 2
    assert not row['current_parser_compatible']
    assert row['eq_atoms'] == 1


def test_inventory_reports_source_parenthesis_anomaly_without_repair(tmp_path):
    entry = source(tmp_path, 'rule(; type in {HR}; {read}; teams ] treatingTeam))\n')
    before = (tmp_path/'policy.abac').read_bytes()
    row = inventory.census(entry)
    assert row['source_rule_parenthesis_anomalies'] == 1
    assert row['contains_atoms'] == 1
    assert not row['current_parser_compatible']
    assert (tmp_path/'policy.abac').read_bytes() == before


def test_unknown_constraint_is_never_silently_dropped(tmp_path):
    entry = source(tmp_path, 'rule(; ; {read}; project ~= project)\n')
    with pytest.raises(ValueError, match='Unsupported constraint'):
        inventory.census(entry)
