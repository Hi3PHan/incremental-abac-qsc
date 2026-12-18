import json
from pathlib import Path
import random
from types import SimpleNamespace

import pytest

from experiments.run_population_generalization import oracle_worker
from src.research.evaluate import Evaluator
from src.research.generalization_protocol import PopulationStore, make_scenario, metrics, select
from src.research.population_generator_v1 import distribution, generate, write_json
from src.research.relational_queries import QueryScheduler
from src.research.relational_refinement import simplify_verified
from src.research.model import Label, Atom
from src.research.dtrm_rules import canonical_rule
from tests.test_relational_log_ab import multihop_graph
from src.research.relational_log import type_guards
from src.research.log_adapter import file_hash


LOGS=dict(pool_fraction=.2,held_fraction=.2,zipf_exponent=1.2)


def scenario_data(scenario):
    graph=multihop_graph();e=Evaluator(graph);requests=[e.permission(i) for i in range(e.n)]
    truth={r:'PERMIT' if graph.resources[r[1]]['project'] in
        graph.resolve('subject',r[0],'teams.projects.id') else 'DENY' for r in requests}
    return graph,requests,truth,make_scenario(graph,requests,truth,scenario,11,LOGS)


@pytest.mark.parametrize('scenario',[dict(coverage=.2),dict(coverage=.2,activity_endpoint='subject'),
    dict(coverage=.2,activity_endpoint='resource'),dict(coverage=.2,held_endpoint='subject'),
    dict(coverage=.2,held_endpoint='resource'),dict(coverage=.2,hide_permit_fraction=.5)])
def test_log_pool_and_held_regions_disjoint_and_deterministic(scenario):
    graph,requests,truth,(train,pool,hidden,audit)=scenario_data(scenario)
    assert (train,pool,hidden,audit)==make_scenario(graph,requests,truth,scenario,11,LOGS)
    assert not {o.permission for o in train}&set(pool)
    assert not set(hidden)&set(pool)
    assert all(o.confirmed_label!=Label.UNKNOWN for o in train)
    assert all(r[0] not in audit['held_subjects'] and r[1] not in audit['held_resources'] for r in pool)
    assert all(o.permission[0] not in audit['held_subjects'] and o.permission[1] not in audit['held_resources'] for o in train)
    assert len(pool)==sum(round(.2*sum(v==label for r,v in truth.items()
        if r[0] not in audit['held_subjects'] and r[1] not in audit['held_resources'])) for label in ['PERMIT','DENY'])


def test_oracle_only_returns_requested_labels_and_rejects_outside_pool(tmp_path):
    graph,requests,truth,(_,pool,_,_)=scenario_data(dict(coverage=.2))
    path=tmp_path/'truth.json';write_json(path,dict(pool=pool,labels={'\t'.join(r):truth[r] for r in pool}))
    out=tmp_path/'output';out.mkdir()
    spec=dict(truth=str(path),truth_sha256=file_hash(path),requests=pool[:2])
    oracle_worker(spec,out)
    labels=json.loads((out/'labels.json').read_text())
    assert [tuple(r['request']) for r in labels]==pool[:2]
    assert all(set(r)=={'request','label','provenance'} for r in labels)
    with pytest.raises(ValueError,match='outside'):oracle_worker(dict(spec,requests=[next(r for r in requests if r not in pool)]),out)


def test_query_restricts_reserved_pool_prefix_and_budget():
    graph,requests,truth,(train,pool,_,audit)=scenario_data(dict(coverage=.2))
    prefixes=[];dummy=SimpleNamespace(rules=(),partitions=[])
    for budget in [0,1,2,50]:
        scheduler=QueryScheduler(graph,strategy='random',seed=19,budget=budget,pool_requests=pool,
            excluded=[o.permission for o in train])
        while scheduler.select_batch([dummy,dummy],train,size=1):pass
        assert len(scheduler.queried)==min(budget,len(pool))
        assert set(scheduler.queried)<=set(pool)
        prefixes.append(scheduler.queried)
    for before,after in zip(prefixes,prefixes[1:]):assert before==after[:len(before)]
    with pytest.raises(ValueError,match='duplicate'):QueryScheduler(graph,strategy='random',seed=1,pool_requests=pool*2)


def test_population_gate_denies_before_any_test_file_read(tmp_path):
    write_json(tmp_path/'population_manifest.lock.json',dict(populations=[dict(role='test')]))
    store=PopulationStore(tmp_path)
    with pytest.raises(PermissionError,match='sealed'):store.load(dict(role='test'))
    assert store.reads==[]
    with pytest.raises(PermissionError):PopulationStore(tmp_path,confirmation=True)


def test_deny_all_precision_is_undefined():
    assert metrics(0,3,15)['precision'] is None
    assert metrics(0,3,15)['recall']==0


def test_selection_all_populations_all_seeds_and_deterministic_ties():
    populations=[dict(id=p,family='F',role='validation') for p in ['v1','v2','v3']]
    protocol=dict(seeds=[1,2,3,4,5],precision_thresholds=[.9,.95,.99],recall_min=.9,configuration_order=['c1','c2','c3'])
    rows=[]
    for config,wsc in [('c1',2),('c2',2),('c3',1)]:
        for p in ['v1','v2','v3']:
            for seed in protocol['seeds']:
                rows.append(dict(family='F',scenario='S',method='A',configuration=config,population=p,seed=seed,
                    role='validation',scope='universe',train_wsc=wsc,fit_seconds=1.,wsc=wsc,
                    precision=.8 if config=='c3' and p=='v3' and seed==5 else .96,recall=.95,fpr=.1,jaccard=.9,tp=19,fp=1,tn=9,fn=1))
    result=select(rows,populations,protocol)
    assert [r['configuration'] for r in result['choices']]==['c1','c1',None]
    assert result['choices'][-1]['status']=='không đạt ngưỡng'
    assert result==select(list(reversed(rows)),populations,protocol)
    with pytest.raises(ValueError,match='validation'):select([dict(rows[0],role='test')],populations,protocol)
    incomplete=select([r for r in rows if r['seed']!=5],populations,protocol)
    assert all(c['configuration'] is None for c in incomplete['choices'])


def test_id_invariant_fingerprint_does_not_count_namespace_as_new_population():
    from src.research.relational_populations import namespace_catalogue
    graph=multihop_graph();renamed,_=namespace_catalogue(graph,'new_namespace')
    assert distribution(graph)['id_invariant_fingerprint']==distribution(renamed)['id_invariant_fingerprint']
    renamed.nodes[next(iter(renamed.users))]['active']=False
    assert distribution(graph)['id_invariant_fingerprint']!=distribution(renamed)['id_invariant_fingerprint']


@pytest.mark.parametrize('family,n',[('eWorkforce',5),('e-doc',75)])
def test_seed_reproduces_graph_reference_and_source_in_separate_processes(family,n,tmp_path):
    spec=dict(id='repro_population',family=family,N=n,seed=987631,density=.5,odds=.5)
    first=generate(spec,tmp_path/'first');second=generate(spec,tmp_path/'second')
    for name in ['graph.json','reference.json','reference.oral','original.abac_txt','distribution.json']:
        assert first['artifacts'][name]==second['artifacts'][name]
    assert first['schema_sha256']==second['schema_sha256']
    assert first['reference_sha256']==second['reference_sha256']


def test_simplification_retains_train_universe_with_empty_relations_and_negation():
    graph=multihop_graph();graph.users['u3']['teams']=frozenset()
    rule=canonical_rule([*type_guards(graph,'User','Document'),
        Atom('constraint','teams.projects.id','not_contains',other_path='project.id')],{'read'},'ORAL2')
    result,report,_=simplify_verified([rule],graph,budget=100)
    assert Evaluator(graph).policy(result)==Evaluator(graph).policy([rule])
    assert report['permissions_preserved']


@pytest.mark.parametrize('method',['A','B'])
def test_public_feature_cache_matches_uncached_policies_and_matrices_across_batches(method):
    from src.research.relational_log import RelationalLogLearner, PublicFeatureCache
    from tests.test_relational_log_ab import training_events, event
    graph=multihop_graph();graph.actions=('read','view');cache=PublicFeatureCache()
    from dataclasses import replace
    first=training_events()+[replace(event('u1','d1'),permission=('u1','d1','view'))]
    batches=[first,first+[event('u1peer','d1'),event('u1peer','d2',False)]]
    for events in batches:
        plain=RelationalLogLearner(method=method);cached=RelationalLogLearner(method=method,feature_cache=cache)
        assert cached.fit(graph,events)==plain.fit(graph,events)
        assert [(p.dictionary_sha256,p.matrix_sha256) for p in cached.partitions]==[(p.dictionary_sha256,p.matrix_sha256) for p in plain.partitions]
        for a,b in zip(cached.partitions,plain.partitions):
            import numpy as np
            assert np.array_equal(a.raw_matrix,b.raw_matrix)
    graph.users['u1']['active']=False
    with pytest.raises(ValueError,match='graph changed'):RelationalLogLearner(method=method,feature_cache=cache).fit(graph,batches[0])


def test_direct_read_audit_gate_blocks_development_test_access(tmp_path):
    from src.research.generalization_protocol import DevelopmentReadGate
    gate=DevelopmentReadGate(tmp_path)
    with pytest.raises(PermissionError):gate.hook('open',(str(tmp_path/'sealed_test/graph.json'),'r',0))
    gate.hook('open',(str(tmp_path/'populations/graph.json'),'r',0))
    assert len(gate.blocked)==1


@pytest.mark.parametrize('empty_policy',[False,True])
def test_export_java_native_empty_relations_negation_and_inheritance(tmp_path,empty_policy):
    from src.research.baselines import author_permissions
    from src.research.reporting import oral_catalogue_text,oral_rules_text
    graph=multihop_graph();graph.schema['SpecialUser']=dict(parent='User',fields={})
    graph.users['u1']['__type__']='SpecialUser';graph.users['u3']['teams']=frozenset()
    rules=[] if empty_policy else [canonical_rule([*type_guards(graph,'User','Document'),
        Atom('constraint','teams.projects.id','not_contains',other_path='project.id')],{'read'},'ORAL2')]
    source=tmp_path/'combined.oral';source.write_text(oral_catalogue_text(graph)+oral_rules_text(rules))
    native,_=author_permissions(source,'ORAL2',tmp_path/'native',timeout=30)
    e=Evaluator(graph);assert e.permission_bits(native)==e.policy(rules)
