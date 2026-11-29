import json
from copy import deepcopy

import pytest

from src.research.evaluate import Evaluator
from src.research.io import rule_from_json
from src.research.log_adapter import (LogEvent,catalogue_document,catalogue_from_document,
                                     event_from_row,read_log,scoped_observations)
from src.research.log_to_rebac import LogToReBAC,main
from src.research.model import Label
from src.research.parser import parse
from tests.test_dtrm import graph


def event(s='a',r='y',label=Label.PERMIT,*,time=0,version='0',epoch='0'):
    return LogEvent((s,r,'read'),time,version,epoch,label,label,'test_authority')


def row(**changes):
    result=dict(subject='a',resource='y',action='read',timestamp=0,graph_version='0',
                policy_epoch='0',decision='PERMIT')
    result.update(changes);return result


def test_catalogue_is_policy_free_validates_references_and_roundtrips_sets():
    c=graph();c.schema['Person']['fields']['team']=('Team','many')
    for i in ['a','b']:c.nodes[i]['team']=frozenset({c.nodes[i]['team']})
    doc=json.loads(json.dumps(catalogue_document(c)));restored=catalogue_from_document(doc)
    assert restored.nodes==c.nodes and restored.actions==c.actions
    with pytest.raises(ValueError,match='policy-free'):catalogue_from_document(dict(doc,rules=[]))
    doc['nodes']['a']['team']={'set':['nonexistent']}
    with pytest.raises(ValueError,match='reference'):catalogue_from_document(doc)


def test_log_decisions_are_unconfirmed_unless_explicitly_trusted():
    assert event_from_row(row(decision='DENY')).confirmed_label==Label.UNKNOWN
    assert event_from_row(row(decision='DENY'),authoritative_decisions=True).confirmed_label==Label.DENY
    with pytest.raises(ValueError,match='provenance'):event_from_row(row(confirmed_label='PERMIT'))
    with pytest.raises(ValueError,match='timestamp'):event_from_row(row(timestamp=1.5))
    with pytest.raises(ValueError,match='timestamp'):event_from_row(row(timestamp=True))


def test_scope_rejects_conflicts_and_does_not_learn_from_future_or_stale_labels():
    c=graph()
    events=[event(),event(time=1),event('b','x',time=3),event('a','x',Label.DENY,version='old'),
            event('a','x',Label.DENY,epoch='old')]
    obs,stats=scoped_observations(events,c,policy_epoch='0',as_of=1)
    assert len(obs)==1 and stats['duplicate_events']==1 and stats['future_events']==1
    assert stats['foreign_snapshot_events']==2
    with pytest.raises(ValueError,match='conflicting'):
        scoped_observations([event(),event(label=Label.DENY,time=1)],c,policy_epoch='0',as_of=1)
    with pytest.raises(ValueError,match='endpoint'):
        scoped_observations([event(s='missing')],c,policy_epoch='0',as_of=0)


@pytest.mark.parametrize('backend',['vt','hybrid'])
def test_positive_only_learns_relation_and_generalizes_to_new_objects(backend,tmp_path):
    c=graph();flow=LogToReBAC(backend=backend,max_unknown_fraction=.8)
    flow.fit(c,[event(),event('b','x')])
    e=Evaluator(c);expected=e.permission_bits([('a','y','read'),('b','x','read')])
    assert e.policy(flow.rules)==expected
    assert any(a.side=='constraint' for r in flow.rules for a in r.atoms)
    assert not any(r.uses_identity for r in flow.rules)
    assert flow.report['complete_acl_used'] is False and flow.report['negative_labels']==0
    extended=deepcopy(c)
    extended.nodes['new-user']={'id':'new-user','__type__':'Person','team':'t1'}
    extended.nodes['new-doc']={'id':'new-doc','__type__':'Document','team':'t1'}
    extended.users['new-user']=extended.nodes['new-user'];extended.resources['new-doc']=extended.nodes['new-doc']
    e2=Evaluator(extended)
    assert e2.policy(flow.rules)&e2.permission_bits([('new-user','new-doc','read')])
    assert not e2.policy(flow.rules)&e2.permission_bits([('new-user','x','read')])
    flow.export(tmp_path)
    exported=json.loads((tmp_path/'policy.json').read_text())
    assert e.policy(tuple(rule_from_json(r) for r in exported['rules']))==expected
    native=tmp_path/'combined.abac_txt'
    native.write_text((tmp_path/'objects.oral').read_text()+(tmp_path/'policy.oral').read_text())
    assert e.policy(parse(native).reference_rules)==expected


def test_unknown_is_not_negative_and_repeated_events_do_not_inflate_support():
    c=graph();events=[event()]*20
    flow=LogToReBAC(backend='vt',max_unknown_fraction=.8)
    flow.fit(c,events)
    assert flow.report['positive_labels']==1 and flow.report['negative_labels']==0
    assert flow.report['unknown_requests']==3
    assert flow.report['identity_rules']==1 # insufficient distinct support is explicit


def test_unconfirmed_or_empty_log_reports_insufficient_evidence_and_exports_default_deny(tmp_path):
    flow=LogToReBAC()
    flow.fit(graph(),[event_from_row(row())])
    assert flow.rules==() and flow.report['status']=='insufficient_evidence'
    flow.export(tmp_path)
    assert json.loads((tmp_path/'policy.json').read_text())['default_decision']=='DENY'
    assert flow.report['export_validation']=='json_matched_empty_oral_policy'


def test_graph_change_requires_fresh_evidence_and_recomputes_relation():
    c=graph();flow=LogToReBAC(backend='vt')
    old=[event(),event('b','x')];flow.fit(c,old)
    changed=deepcopy(c);changed.graph_version='1'
    changed.nodes['a']['team']='t2'
    current=[event('a','x',time=1,version='1'),event('b','x',time=1,version='1')]
    flow.fit(changed,old+current,as_of=1,valid_from=1)
    e=Evaluator(changed)
    assert flow.report['scope']['foreign_snapshot_events']==2
    assert e.policy(flow.rules)&e.permission_bits([('a','x','read')])
    assert not e.policy(flow.rules)&e.permission_bits([('a','y','read')])


def test_confirmed_denial_and_policy_epoch_invalidate_previous_learning():
    c=graph();flow=LogToReBAC(backend='hybrid')
    events=[event(),event('b','x')]
    flow.fit(c,events)
    events.extend([event(label=Label.DENY,time=1,epoch='1'),event('b','x',time=1,epoch='1')])
    flow.fit(c,events,policy_epoch='1',as_of=1,valid_from=1)
    e=Evaluator(c)
    assert not e.policy(flow.rules)&e.permission_bits([('a','y','read')])
    assert flow.report['confirmed_deny_violations']==0
    assert flow.report['positive_labels']==flow.report['negative_labels']==1


def test_query_runs_without_proposal_counts_abstentions_and_respects_pool():
    c=graph();asked=[];pool=[('a','x','read'),('b','x','read')]
    def labeler(permission,version,epoch):
        asked.append(permission);return Label.UNKNOWN
    flow=LogToReBAC(backend='dtrm')
    flow.fit(c,[event()],labeler=labeler,query_budget=10,query_pool=pool)
    assert set(asked)==set(pool) and len(asked)==2
    assert flow.report['label_queries']==2 and flow.report['labels_received']==0
    assert flow.rules==() and flow.report['status']=='incomplete_draft'


def test_small_search_budget_is_reported_not_claimed_complete():
    flow=LogToReBAC(backend='vt',max_expansions=1)
    flow.fit(graph(),[event(),event('b','x')])
    assert flow.report['components'][0]['status']=='search_budget_exhausted'
    assert flow.report['status']=='incomplete_draft'


def test_csv_and_cli_run_from_graph_and_log_without_policy(tmp_path,capsys):
    graph_file=tmp_path/'graph.json';graph_file.write_text(json.dumps(catalogue_document(graph())))
    log_file=tmp_path/'events.csv'
    log_file.write_text('subject,resource,action,timestamp,graph_version,policy_epoch,decision\n'
                        'a,y,read,0,0,0,PERMIT\nb,x,read,0,0,0,PERMIT\n')
    assert len(read_log(log_file))==2
    output=tmp_path/'out'
    assert main(['--graph',str(graph_file),'--log',str(log_file),'--output',str(output),
                 '--as-of','0','--authoritative-decisions','--backend','vt'])==0
    report=json.loads((output/'report.json').read_text())
    assert report['relational_rules']>0 and report['negative_labels']==0
    assert report['unrecovered_confirmed_permits']==0


def test_stream_cli_scopes_graph_and_policy_versions(tmp_path):
    c=graph();g=tmp_path/'graph.json';g.write_text(json.dumps(catalogue_document(c)))
    snapshots=tmp_path/'snapshots.json'
    snapshots.write_text(json.dumps([dict(graph='graph.json',policy_epoch=str(i),valid_from=i,as_of=i) for i in range(2)]))
    log=tmp_path/'events.jsonl'
    log.write_text('\n'.join(json.dumps(r) for r in [row(),row(subject='b',resource='x'),
        row(timestamp=1,policy_epoch='1',decision='DENY'),row(subject='b',resource='x',timestamp=1,policy_epoch='1')]))
    out=tmp_path/'out'
    main(['--snapshots',str(snapshots),'--log',str(log),'--output',str(out),'--authoritative-decisions'])
    report=json.loads((out/'snapshot_001/report.json').read_text())
    assert report['negative_labels']==1 and report['positive_labels']==1
    assert report['confirmed_deny_violations']==0
