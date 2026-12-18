from pathlib import Path
import pytest
from src.research.reporting import oral_catalogue_text,oral_rules_text,oral_policy_similarity,reference_metrics
from src.research.parser import parse
from src.research.evaluate import Evaluator
from src.research.model import Atom,Catalogue,Rule,Observation,Label
from src.research.dtrm import DTRMMiner


def acl(e,permissions):
    return [Observation(p,Label.PERMIT,Label.PERMIT,0,e.catalogue.graph_version,'benchmark_acl') for p in permissions]


def graph():
    nodes={'a':{'id':'a','__type__':'Person','team':'t1'},
           'b':{'id':'b','__type__':'Person','team':'t2'},
           't1':{'id':'t1','__type__':'Team'},'t2':{'id':'t2','__type__':'Team'},
           'x':{'id':'x','__type__':'Document','team':'t2'},
           'y':{'id':'y','__type__':'Document','team':'t1'}}
    return Catalogue({k:nodes[k] for k in ['a','b']},{k:nodes[k] for k in ['x','y']},('read',),nodes,
        {'Person':{'fields':{'team':('Team','one')}},'Team':{'fields':{}},
         'Document':{'fields':{'team':('Team','one')}}},'ORAL2')


def test_exported_learned_oral_ast_keeps_permissions_and_wsc(tmp_path):
    c=graph();e=Evaluator(c);m=DTRMMiner(c,complete_acl=True);target=[('a','y','read'),('b','x','read')]
    m.fit(acl(e,target))
    path=tmp_path/'learned.abac_txt';path.write_text(oral_catalogue_text(c)+oral_rules_text(m.rules))
    parsed=parse(path);fresh=Evaluator(parsed.catalogue)
    assert fresh.policy(parsed.reference_rules)==fresh.permission_bits(target)
    assert sum(r.wsc for r in m.rules)==sum(r.wsc for r in parsed.reference_rules)


def test_native_oral_export_declares_class_boundary_and_comma_sets(tmp_path):
    c=graph();c.schema['Person']['fields']['teams']=('Team','many')
    for node in c.users.values():node['teams']=frozenset({'t1','t2'})
    c.actions=('read','write')
    rule=Rule((Atom('subject','__type__','isa',('Person',)),
               Atom('resource','__type__','isa',('Document',)),
               Atom('subject','id','in',('a','b'))),frozenset(c.actions),'ORAL2')
    text=oral_catalogue_text(c)+oral_rules_text([rule])
    assert text.index('# End Of Class Model')<text.index('object(')
    assert 'teams={t1, t2}' in text and 'id in {a, b}' in text and '{read, write}' in text
    p=tmp_path/'export.oral';p.write_text(text)
    parsed=parse(p)
    assert parsed.catalogue.nodes==c.nodes
    assert Evaluator(c).policy(parsed.reference_rules)==Evaluator(c).policy([rule])


def test_paper_structural_metric_is_directional_and_stays_in_same_language():
    types=(Atom('subject','__type__','isa',('Person',)),Atom('resource','__type__','isa',('Document',)))
    read=Rule(types,frozenset({'read'}),'ORAL2');write=Rule(types,frozenset({'write'}),'ORAL2')
    assert oral_policy_similarity([read],[read])==1
    assert oral_policy_similarity([read],[read,write])==1
    assert oral_policy_similarity([read,write],[read])==pytest.approx(11/12)
    with pytest.raises(ValueError,match='languages'):oral_policy_similarity([read],[Rule((),frozenset({'read'}),'ABAC')])


def test_inherited_exact_partition_uses_exportable_root_id_condition():
    nodes={'p':{'id':'p','__type__':'Person'},'n':{'id':'n','__type__':'Nurse'},'d':{'id':'d','__type__':'Document'}}
    c=Catalogue({'p':nodes['p'],'n':nodes['n']},{'d':nodes['d']},('read',),nodes,
        {'Person':{'fields':{}},'Nurse':{'parent':'Person','fields':{}},'Document':{'fields':{}}},'ORAL2')
    e=Evaluator(c);m=DTRMMiner(c,complete_acl=True);m.fit(acl(e,[('p','d','read')]))
    text=oral_rules_text(m.rules)
    assert 'id in {p}' in text and '__type__' not in text


def test_reference_metrics_use_verified_simplified_rules_and_detect_tampering(tmp_path):
    import hashlib,json
    from src.research.io import rule_json
    types=(Atom('subject','__type__','isa',('Person',)),Atom('resource','__type__','isa',('Document',)))
    rule=Rule(types,frozenset({'read'}),'ORAL2')
    reference=tmp_path/'references'/'d';reference.mkdir(parents=True)
    learned=tmp_path/'learned';learned.mkdir()
    payload=json.dumps([rule_json(rule)])
    (reference/'rules.json').write_text(payload);(learned/'rules.json').write_text(payload)
    validation=dict(status='validated',source_sha256='source',rules_sha256=hashlib.sha256(payload.encode()).hexdigest(),
        simplified_reference_wsc=rule.wsc,reference_kind='native_simplified_original',implementation_sha256='native')
    (reference/'validation.json').write_text(json.dumps(validation))
    row=dict(language='ORAL2',dataset='d',source_sha256='source',artifact_folder=str(learned),wsc=rule.wsc)
    result=reference_metrics(row,tmp_path/'references')
    assert result['syntactic_similarity_mined_to_reference']==1.
    assert result['wsc_ratio_simplified_reference']==1.
    (reference/'rules.json').write_text('[]')
    assert reference_metrics(row,tmp_path/'references')['structural_reference_status']=='stale_or_failed_reference'
