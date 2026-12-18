from copy import deepcopy

import pytest

from experiments.validate_research_graphs import reconstruct
from src.research.evaluate import Evaluator
from src.research.graph import system_edges
from src.research.parser import parse


def catalogue(tmp_path):
    source=tmp_path/'graph.abac'
    source.write_text('''class(User; ; teams:Team*; active:Boolean)
class(Doctor; User)
class(Team; )
class(Record; ; team:Team)
object(Team; id=t)
object(Team; id=other)
object(Doctor; id=d; teams={t}; active=true)
object(Record; id=r; team=t)
rule(Doctor; active in {true}; Record; ; teams.id contains team.id; {read write})
''')
    return parse(source)


def test_conversion_recovers_inheritance_sets_literals_and_permissions(tmp_path):
    dataset=catalogue(tmp_path)
    restored=reconstruct(dataset.catalogue,system_edges(dataset.catalogue))
    assert restored.nodes==dataset.catalogue.nodes
    assert Evaluator(restored).policy(dataset.reference_rules)==Evaluator(dataset.catalogue).policy(dataset.reference_rules)


def test_conversion_reads_attributes_from_edges_not_original_data(tmp_path):
    dataset=catalogue(tmp_path)
    edges=system_edges(dataset.catalogue)
    changed=deepcopy(dataset.catalogue)
    changed.nodes['d']['teams']=frozenset({'other'})
    changed.nodes['d']['active']=False
    restored=reconstruct(changed,edges)
    assert restored.nodes['d']['teams']==frozenset({'t'})
    assert restored.nodes['d']['active'] is True
    assert Evaluator(restored).policy(dataset.reference_rules).bit_count()==2


def test_conversion_rejects_multiple_values_in_single_reference(tmp_path):
    dataset=catalogue(tmp_path)
    edges=system_edges(dataset.catalogue)|{('r','ref:team','other')}
    with pytest.raises(ValueError,match='multiple values'):
        reconstruct(dataset.catalogue,edges)
