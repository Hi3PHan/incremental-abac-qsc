import json
from pathlib import Path
import subprocess
import sys

import pytest

from src.research.evaluate import Evaluator
from src.research.log_adapter import LogEvent,catalogue_document,file_hash
from src.research.model import Catalogue,Label
from src.research.relational_log import RelationalLogLearner,RowEvaluator,classification_metrics
from src.research.relational_log_worker import ReadGuard,implementation_hash


def multihop_graph():
    schema={'User':{'fields':{'teams':('Team','many'),'active':('Boolean','one')}},
            'Team':{'fields':{'projects':('Project','many')}},'Project':{'fields':{}},
            'Document':{'fields':{'project':('Project','one')}}}
    nodes={}
    for i in range(1,4):
        nodes[f'p{i}']={'id':f'p{i}','__type__':'Project'}
        nodes[f't{i}']={'id':f't{i}','__type__':'Team','projects':frozenset({f'p{i}'})}
        for suffix in ['', 'peer']:
            identity=f'u{i}{suffix}'
            nodes[identity]={'id':identity,'__type__':'User','teams':frozenset({f't{i}'}),'active':True}
        nodes[f'd{i}']={'id':f'd{i}','__type__':'Document','project':f'p{i}'}
    return Catalogue({i:n for i,n in nodes.items() if n['__type__']=='User'},
                     {i:n for i,n in nodes.items() if n['__type__']=='Document'},('read',),nodes,schema,'ORAL2')


def event(s,r,permit=True):
    label=Label.PERMIT if permit else Label.DENY
    return LogEvent((s,r,'read'),0,'0','0',label,label,'explicit_test_log')


def training_events():
    return [event('u1','d1'),event('u1','d2',False),event('u2','d2'),
            event('u2','d3',False),event('u3','d3'),event('u3','d1',False)]


@pytest.mark.parametrize('method',['A','B'])
def test_multihop_rule_learned_from_rows_and_applies_to_unlogged_peer(method,tmp_path):
    graph=multihop_graph();learner=RelationalLogLearner(method=method,feature_mode='relational')
    learner.fit(graph,training_events())
    assert learner.report['training']['fp']==learner.report['training']['fn']==0
    assert learner.report['training_requests']==6
    assert learner.report['unlogged_labels_created']==0
    assert any(a.path=='teams.projects.id' and a.other_path=='project.id' for r in learner.rules for a in r.atoms)
    row=RowEvaluator(graph)
    assert row.policy(('u1peer','d1','read'),learner.rules)
    assert not row.policy(('u2peer','d1','read'),learner.rules)
    assert all(not r.uses_identity for r in learner.rules)
    learner.export(tmp_path)
    cards=json.loads((tmp_path/'candidates.json').read_text())
    assert all(c['contradictions']==0 and c['status']=='pending_review' for c in cards)
    assert learner.report['export_validation']=='own_json_and_oral_roundtrip_matched'


def test_A_and_B_have_identical_training_matrices_and_dictionary():
    a=RelationalLogLearner(method='A');b=RelationalLogLearner(method='B')
    a.fit(multihop_graph(),training_events());b.fit(multihop_graph(),training_events())
    assert [p.matrix_sha256 for p in a.partitions]==[p.matrix_sha256 for p in b.partitions]
    assert [p.dictionary_sha256 for p in a.partitions]==[p.dictionary_sha256 for p in b.partitions]
    assert [p.observations for p in a.partitions]==[p.observations for p in b.partitions]


@pytest.mark.parametrize('method',['A','B'])
def test_conjunction_of_static_and_relational_predicates(method):
    graph=multihop_graph();graph.nodes['u1peer']['active']=False
    rows=training_events()+[event('u1peer','d1',False),event('u1peer','d2',False)]
    learner=RelationalLogLearner(method=method);learner.fit(graph,rows)
    assert learner.report['training']['fp']==learner.report['training']['fn']==0
    assert any(a.side=='constraint' for r in learner.rules for a in r.atoms)
    assert any(a.path=='active' for r in learner.rules for a in r.atoms)


def test_unary_ablation_reports_unexpressible_relation_without_identity_fallback():
    learner=RelationalLogLearner(method='A',feature_mode='unary')
    learner.fit(multihop_graph(),training_events())
    assert learner.report['status']=='incomplete'
    assert learner.report['partitions'][0]['status']=='unexpressible'
    assert learner.report['training']['fn']==3 and learner.rules==()


def test_heldout_or_reference_parameters_are_not_admitted():
    learner=RelationalLogLearner()
    with pytest.raises(TypeError):learner.fit(multihop_graph(),training_events(),truth=1)
    with pytest.raises(TypeError):RelationalLogLearner(complete_acl=True)


def test_single_class_is_explicit_and_does_not_create_training_labels():
    learner=RelationalLogLearner();learner.fit(multihop_graph(),[event('u1','d1')])
    assert learner.report['training_requests']==1
    assert learner.report['partitions'][0]['single_class'] is True
    assert learner.report['unlogged_labels_created']==0


def test_row_semantics_match_domain_evaluator_including_empty_negative_paths():
    graph=multihop_graph();graph.nodes['u3']['teams']=frozenset()
    learner=RelationalLogLearner();learner.fit(graph,training_events())
    row=RowEvaluator(graph);e=Evaluator(graph)
    for partition in learner.partitions:
        for atom in partition.features:
            for s in graph.users:
                for r in graph.resources:
                    assert row.atom((s,r,'read'),atom)==bool(e.atom_pairs(atom)&(1<<(e.ui[s]*len(e.resources)+e.ri[r])))


def test_B_budget_limit_is_reported_and_never_filled_with_hidden_labels():
    learner=RelationalLogLearner(method='B',max_expansions=1)
    learner.fit(multihop_graph(),training_events())
    assert learner.report['partitions'][0]['status']=='search_budget_exhausted'
    assert learner.report['status']=='incomplete' and learner.report['unlogged_labels_created']==0


def test_worker_guard_blocks_test_and_reference_reads(tmp_path):
    train=tmp_path/'train.jsonl';train.write_text('')
    test=tmp_path/'test.jsonl';test.write_text('held-out-label-canary')
    reference=tmp_path/'source-policy.abac';reference.write_text('reference-policy-canary')
    output=tmp_path/'out';output.mkdir()
    guard=ReadGuard(inputs=[train],output=output)
    for forbidden in [test,reference]:
        with pytest.raises(PermissionError,match='allowlist'):guard.hook('open',(str(forbidden),'r',0))
    script='\n'.join([
        'import sys', 'from pathlib import Path',
        'from src.research.relational_log_worker import ReadGuard',
        f'g=ReadGuard(inputs=[{str(train)!r}],output={str(output)!r})',
        'sys.addaudithook(g.hook)',f'Path({str(test)!r}).read_text()'])
    result=subprocess.run([sys.executable,'-c',script],capture_output=True,text=True)
    assert result.returncode!=0 and 'allowlist' in result.stderr
    assert 'held-out-label-canary' not in result.stdout+result.stderr


def test_cli_worker_exports_read_audit_from_graph_and_training_log(tmp_path):
    graph=tmp_path/'graph.json';graph.write_text(json.dumps(catalogue_document(multihop_graph())))
    log=tmp_path/'train.jsonl'
    rows=[]
    for e in training_events():
        s,r,a=e.permission
        rows.append(dict(subject=s,resource=r,action=a,timestamp=0,graph_version='0',policy_epoch='0',
                         decision=e.decision.value,confirmed_label=e.confirmed_label.value,provenance=e.provenance))
    log.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    output=tmp_path/'out';config=tmp_path/'worker.json'
    config.write_text(json.dumps(dict(graph=str(graph),train_log=str(log),output=str(output),method='A',
        feature_mode='relational',config={},implementation_sha256=implementation_hash(),
        graph_sha256=file_hash(graph),train_log_sha256=file_hash(log))))
    result=subprocess.run([sys.executable,'-m','src.research.relational_log_worker','--config',str(config)],
                          capture_output=True,text=True)
    assert result.returncode==0,result.stderr
    audit=json.loads((output/'access_audit.json').read_text())
    assert audit['blocked_reads']==[]
    assert str(graph.resolve()) in audit['data_reads'] and str(log.resolve()) in audit['data_reads']
    assert audit['reference_policy_available_to_worker'] is False


def test_metrics_do_not_invent_quality_for_missing_classes_or_predictions():
    graph=multihop_graph();row=RowEvaluator(graph)
    empty=classification_metrics(row,(),[])
    assert all(empty[k] is None for k in ['precision','recall','f1','fpr','balanced_accuracy'])
    positive=classification_metrics(row,(),[event('u1','d1')])
    # LogEvent and Observation both expose confirmed_label and permission.
    assert positive['recall']==0 and positive['precision'] is None
    assert positive['fpr'] is None and positive['fn']==1
    negative=classification_metrics(row,(),[event('u1','d2',False)])
    assert negative['recall'] is None and negative['specificity']==1
    assert negative['fpr']==0 and negative['balanced_accuracy'] is None


@pytest.mark.parametrize('mode,index',[('subject',0),('resource',1)])
def test_endpoint_splits_hold_labels_out_for_the_requested_endpoint(mode,index):
    from experiments.run_relational_log_ab import split_rows
    rows=[event(s,r,s.split('peer')[0][1:]==r[1:])
          for s in multihop_graph().users for r in multihop_graph().resources]
    train,test,metadata=split_rows(rows,multihop_graph(),1103,mode)
    assert train and test and len(train)+len(test)==len(rows)
    assert not {o.permission[index] for o in train}&{o.permission[index] for o in test}
    assert metadata['excluded_rows']==0 and metadata['graph_visible_during_training']
    assert split_rows(rows,multihop_graph(),1103,mode)==(train,test,metadata)


def test_unary_paths_ablation_cannot_use_cross_object_constraints():
    learner=RelationalLogLearner(feature_mode='unary_paths')
    learner.fit(multihop_graph(),training_events())
    assert all(a.side!='constraint' for p in learner.partitions for a in p.features)
    assert all(a.side!='constraint' for r in learner.rules for a in r.atoms)
    assert learner.report['learned_root_identity_rules']==0
    assert learner.report['wsc']==learner.report['wsc_guard']+learner.report['wsc_without_guard']


def test_signed_oral_wsc_counts_paths_values_negation_and_actions():
    from src.research.model import Atom,Rule
    rule=Rule((Atom('subject','__type__','isa',('User',)),
               Atom('resource','__type__','isa',('Document',)),
               Atom('subject','active','in',(True,)),
               Atom('constraint','teams.projects.id','not_contains',(),'project.id')),
              frozenset({'read','write'}),'ORAL2')
    assert rule.wsc==2+(1+1)+(3+2+1)


def test_summary_keeps_failed_cells_instead_of_dropping_them(tmp_path):
    (tmp_path/'manifest.json').write_text(json.dumps(dict(implementation_sha256='fixture',datasets=[])))
    (tmp_path/'campaign.json').write_text(json.dumps(dict(jobs=1,completed=0)))
    (tmp_path/'results.json').write_text(json.dumps([dict(key='failed-job',family='e-doc',
        split='entity',arm='B_all',seed=1,status='timeout',process=dict(status='timeout'))]))
    output=tmp_path/'summary.json'
    root=Path(__file__).resolve().parents[1]
    result=subprocess.run([sys.executable,str(root/'experiments/summarize_relational_log_ab.py'),
        str(tmp_path),'--output',str(output)],capture_output=True,text=True)
    assert result.returncode==0,result.stderr
    report=json.loads(output.read_text());cell=report['cells'][0]
    assert cell['attempted']==1 and cell['runs']==0
    assert cell['process_statuses']=={'timeout':1}
    assert cell['recall']['n']==0 and cell['recall']['mean'] is None
    assert len(report['failures'])==1 and report['native_checks']['status']=='not_run'


def test_campaign_and_serial_runtime_preserve_input_guards_and_policy(tmp_path):
    root=Path(__file__).resolve().parents[1]
    inputs=tmp_path/'inputs'/'healthcare';inputs.mkdir(parents=True)
    (inputs/'graph.json').write_text(json.dumps(catalogue_document(multihop_graph())))
    rows=[dict(subject=e.permission[0],resource=e.permission[1],action=e.permission[2],
        timestamp=0,graph_version='0',policy_epoch='0',decision=e.decision.value,
        confirmed_label=e.confirmed_label.value,provenance=e.provenance) for e in training_events()]
    for seed in range(5):
        (inputs/f'partial_uniform_c0.9_n20_s{seed}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    campaign=tmp_path/'campaign'
    result=subprocess.run([sys.executable,str(root/'experiments/run_relational_log_ab.py'),
        '--input-data',str(inputs.parent),'--output',str(campaign),'--families','healthcare',
        '--seeds','101','--splits','request','subject','resource','entity',
        '--arms','A_all','B_all','--workers','2'],capture_output=True,text=True)
    assert result.returncode==0,result.stderr
    report=json.loads((campaign/'campaign.json').read_text())
    assert report['completed']==report['jobs']==8
    assert report['parent_audit']['blocked_reads']==[]
    assert all(c['matched'] for c in report['matrix_checks'])
    runtime=tmp_path/'runtime'
    result=subprocess.run([sys.executable,str(root/'experiments/benchmark_relational_log_runtime.py'),
        str(campaign),'--output',str(runtime),'--seed','101','--repetitions','2'],
        capture_output=True,text=True)
    assert result.returncode==0,result.stderr
    summary=json.loads((runtime/'summary.json').read_text())
    assert summary['attempted']==summary['completed']==12
    assert summary['warmup']==4 and summary['measured']==8
    assert not summary['failures']
    assert all(r['policy_matches_baseline'] and not r['blocked_reads']
               for r in json.loads((runtime/'measurements.json').read_text()))
