from copy import deepcopy
from pathlib import Path
import pytest

from src.research.model import Atom, Catalogue, Label, Observation, Proposal, Rule
from src.research.parser import parse, ParseError
from src.research.evaluate import Evaluator, metrics, predicate, positions
from src.research.miners import BottomUpMiner, EvidenceStore
from src.research.graph import PatternIndex


def write(tmp_path, text):
    p = tmp_path/'policy.abac'; p.write_text(text); return p


def test_nested_set_conditions_are_alternatives_not_flattened(tmp_path):
    ds = parse(write(tmp_path, '''userAttrib(a, role=doctor)
resourceAttrib(x, topics={note nursing})
resourceAttrib(y, topics={note})
resourceAttrib(z, topics={other})
rule(; topics supseteqln {{note nursing} {other}}; {read write};)
'''))
    e = Evaluator(ds.catalogue)
    assert {e.permission(i) for i in range(e.n) if e.policy(ds.reference_rules) & (1 << i)} == {
        ('a', 'x', 'read'), ('a', 'x', 'write'), ('a', 'z', 'read'), ('a', 'z', 'write')}


def test_named_log_rules_and_entirely_missing_attribute(tmp_path):
    ds=parse(write(tmp_path,'userAttrib(a)\nresourceAttrib(x)\nrule(named; ; ; {read write}; )\nrule(absent; missing in {v}; ; {other}; )\n'))
    assert ds.metadata['rule_names']==['named','absent']
    assert Evaluator(ds.catalogue).policy(ds.reference_rules).bit_count()==2


def test_source_repair_requires_opt_in_and_is_logged(tmp_path):
    p = write(tmp_path, 'userAttrib(a)\nresourceAttrib(x)\nrule(; ; {read}; uid=rid))\n')
    with pytest.raises(ParseError): parse(p)
    ds = parse(p, allow_source_repairs=True)
    assert ds.repairs[0]['line'] == 3 and p.read_text().endswith('))\n')


def test_unknown_clauses_fail_and_numeric_strings_are_not_ordered(tmp_path):
    with pytest.raises(ParseError): parse(write(tmp_path, 'rule(unknown syntax; ; {read};)'))
    with pytest.raises(ValueError): predicate('geq', '10', '2')
    assert not predicate('eq', True, 1)
    assert not predicate('not_eq', None, 'x')


def test_observed_deny_is_not_a_negative_training_label():
    c = Catalogue({'a':{'uid':'a'}}, {'x':{'rid':'x'}}, ('read',))
    store = EvidenceStore()
    store.update([Observation(('a','x','read'), Label.DENY)], 0)
    assert store.bits(Evaluator(c)) == (0, 0)
    with pytest.raises(ValueError): store.update([Observation(('a','x','read'), Label.DENY, timestamp=2)], 1)


def test_more_than_two_constraints_are_retained_and_recovered(tmp_path):
    ds = parse(write(tmp_path, '''userAttrib(a, p=1, q=1, t=1)
userAttrib(b, p=2, q=2, t=2)
resourceAttrib(x, p=1, q=1, t=1)
resourceAttrib(y, p=1, q=1, t=2)
resourceAttrib(z, p=1, q=2, t=1)
resourceAttrib(w, p=2, q=1, t=1)
rule(; ; {read write}; p=p, q=q, t=t)
'''))
    assert len(ds.reference_rules[0].atoms) == 3
    e = Evaluator(ds.catalogue); truth = e.policy(ds.reference_rules)
    obs = [Observation(e.permission(i), Label.PERMIT, Label.PERMIT, provenance='test')
           for i in range(e.n) if truth & (1 << i)]
    miner = BottomUpMiner(ds.catalogue, complete_acl=True); miner.fit(obs)
    assert metrics(miner.evaluator.policy(miner.rules), truth)['jaccard'] == 1


def test_oral_inheritance_and_path_multiplicity(tmp_path):
    ds = parse(write(tmp_path, '''class(User; )
class(Doctor; User; teams:Team*)
class(Team; )
class(Record; ; team:Team)
object(Team; id=t)
object(Doctor; id=d; teams={t})
object(Record; id=r; team=t)
rule(User; ; Record; ; id in team.id; {other})
rule(Doctor; ; Record; ; teams.id contains team.id; {read})
'''))
    e = Evaluator(ds.catalogue)
    assert e.catalogue.resolve('subject','d','teams.id') == frozenset({'t'})
    assert e.policy(ds.reference_rules) == 1 << e.index(('d','r','read'))


def test_inverse_paths_cycles_and_incremental_graph_index():
    c = Catalogue({'d':{'id':'d'}}, {'r':{'id':'r'}}, ('read',))
    e = Evaluator(c)
    idx = PatternIndex(e, max_length=3)
    edges = frozenset({('p','doctor','d'), ('r','owner','p'), ('p','loop','p')})
    idx.update(edges, force=True)
    assert idx.coverage[('-doctor','-owner')] == 1
    assert idx.coverage[('-doctor','loop','-owner')] == 1
    changed = edges - {('r','owner','p')}
    idx.update(changed)
    fresh = PatternIndex(Evaluator(c), max_length=3); fresh.update(changed, force=True)
    assert idx.coverage == fresh.coverage == {}


def test_proposal_removal_and_replacement():
    with pytest.raises(ValueError): Proposal('remove')
    old = Rule((Atom('subject','role','in',('old',)),), frozenset({'read'}))
    new = Rule((Atom('subject','role','in',('new',)),), frozenset({'read'}))
    c = Catalogue({}, {}, ('read',)); m = BottomUpMiner(c); m.rules=(new,)
    assert m.propose((old,)) == [Proposal('replace',new,old)]


def test_constraint_cache_invalidates_subject_attribute():
    c=Catalogue({'a':{'uid':'a','dept':'x'}},{'r':{'rid':'r','dept':'x'}},('read',))
    rule=Rule((Atom('constraint','dept','eq',other_path='dept'),),frozenset({'read'}))
    e=Evaluator(c);assert e.rule(rule)==1
    changed=deepcopy(c);changed.users['a']['dept']='y';changed.graph_version='1'
    e.invalidate(changed,['dept'])
    assert e.rule(rule)==Evaluator(changed).rule(rule)==0


def test_oral_empty_set_semantics(tmp_path):
    ds=parse(write(tmp_path,'''class(User; ; teams:Team*)
class(Team; )
class(Resource; ; teams:Team*)
object(User; id=u; teams={})
object(Resource; id=r; teams={})
rule(User; ; Resource; ; teams.id supseteq teams.id; {read})
'''))
    e=Evaluator(ds.catalogue)
    assert e.policy(ds.reference_rules)==0
    atom=Atom('constraint','teams.id','not_superset',other_path='teams.id')
    assert e.atom_pairs(atom)==1


def test_review_cache_expiry_version_and_revocation():
    from src.research.review import ReviewMemory,SimulatedReviewer,review_proposals
    c=Catalogue({'u':{'uid':'u'}},{'r':{'rid':'r'}},('read',))
    e=Evaluator(c);rule=Rule((),frozenset({'read'}));proposal=Proposal('add',rule)
    mem=ReviewMemory(ttl=2)
    deployed,_,stats=review_proposals([proposal],(),e,SimulatedReviewer(0),mem,1)
    assert deployed==() and stats['review_calls']==1
    _,_,stats=review_proposals([proposal],(),e,SimulatedReviewer(0),mem,2,feedback=False)
    assert stats['review_reused']==1 and stats['review_calls']==0
    c.graph_version='1'
    deployed,_,stats=review_proposals([proposal],(),e,SimulatedReviewer(1),mem,2)
    assert deployed==(rule,) and stats['review_calls']==1
    deployed,_,stats=review_proposals([Proposal('remove',previous=rule)],deployed,e,SimulatedReviewer(0),mem,3)
    assert deployed==() and stats['review_calls']==1


def test_incremental_miner_matches_recompute_after_revocation():
    c=Catalogue({'a':{'uid':'a','dept':'x'},'b':{'uid':'b','dept':'y'}},
                {'r':{'rid':'r','dept':'x'}},('read',))
    o=Observation(('a','r','read'),Label.PERMIT,Label.PERMIT,provenance='test')
    inc=BottomUpMiner(c);inc.fit([o]);changed=deepcopy(c);changed.users['a']['dept']='z'
    denial=Observation(o.permission,Label.DENY,Label.DENY,timestamp=1,provenance='test')
    inc.update([denial],changed,now=1,changed_fields=['dept'])
    fresh=BottomUpMiner(changed);fresh.fit([o,denial],now=1)
    assert inc.rules==fresh.rules==()


def test_ranker_does_not_accept_reference_truth_and_checks_cr():
    from src.research.review import ProposalRanker
    import inspect
    assert 'truth' not in inspect.signature(ProposalRanker.rank).parameters
    ranker=ProposalRanker()
    assert ranker.calibrator is not None


def test_live_flow_review_has_no_oracle_and_stale_labels_expire():
    from src.research.flow import ResearchFlow
    c=Catalogue({'u':{'uid':'u'}},{'r':{'rid':'r'}},('read',))
    flow=ResearchFlow(c)
    o=Observation(('u','r','read'),Label.PERMIT,Label.PERMIT,provenance='confirmed_log')
    flow.fit([o]);proposal=flow.propose()[0]
    with pytest.raises(ValueError):flow.review(proposal,accepted=True,graph_version='old')
    flow.review(proposal,accepted=True,graph_version='0')
    assert flow.miner.evaluator.policy(flow.deployed)==1
    changed=deepcopy(c);changed.graph_version='1'
    flow.update([],changed,now=1)
    assert flow.miner.store.bits(flow.miner.evaluator)==(0,0)


def test_dynamic_tape_is_paired_and_grants_have_nonempty_delta(tmp_path):
    from src.research.protocol import dynamic_tape
    ds=parse(write(tmp_path,'userAttrib(a, dept=x)\nresourceAttrib(r, dept=x)\nrule(; ; {read}; dept=dept)\n'))
    first,h1,_=dynamic_tape(ds,'grant',101)
    second,h2,_=dynamic_tape(ds,'grant',101)
    assert h1==h2 and [s['requests'] for s in first]==[s['requests'] for s in second]
    assert len(first)==8 and first[2]['added']==1


def test_new_unknown_log_does_not_erase_still_valid_review_label():
    permission=('u','r','read');store=EvidenceStore(review_ttl=2)
    newer=Observation(permission,Label.DENY,timestamp=2)
    review=Observation(permission,Label.DENY,Label.DENY,timestamp=1,provenance='confirmed_review')
    store.update([newer,review],now=2)
    assert store.observed[permission].timestamp==2 and store.confirmed[permission]==review
    store.expire(3,'0',ttl=2);store.update([review],now=3)
    assert not store.confirmed


def test_public_legacy_parser_refuses_lossy_nested_set_conversion(tmp_path):
    from src.abac_parser import parse_abac_file
    p=write(tmp_path,'userAttrib(a)\nresourceAttrib(r, topics={note})\nrule(; topics supseteqln {{note}}; {read}; )\n')
    with pytest.raises(ParseError,match='cannot preserve'):parse_abac_file(p)


def test_iyer_literal_maximal_size_order_reports_stagnation():
    from src.research.miners import IyerPatternMiner
    c=Catalogue({'u':{'id':'u'}}, {str(i):{'id':str(i)} for i in range(4)}, ('read',))
    miner=IyerPatternMiner(c,complete_acl=True,max_length=3)
    miner.index.coverage={('universal','long','path'):15, ('a',):5, ('b',):9}
    observations=[Observation(('u',str(i),'read'),Label.PERMIT,Label.PERMIT,provenance='test') for i in [0,1]]
    miner.fit(observations)
    assert miner.rules==()
    assert miner.stats['unrecovered_training_permissions']==2
    assert miner.stats['stalled_actions'][0]['pattern']==['universal','long','path']


def test_xu_release_empty_set_dialect_and_wsc(tmp_path):
    ds=parse(write(tmp_path,'''userAttrib(empty, teams={})
userAttrib(nonempty, teams={t})
resourceAttrib(r, teams={t})
rule(; ; {subset}; teams < teams)
rule(teams supseteqln {{}}; ; {empty}; )
'''))
    e=Evaluator(ds.catalogue);bits=e.policy(ds.reference_rules)
    assert {e.permission(i) for i in positions(bits)}=={('empty','r','empty'),('nonempty','r','subset')}
    assert ds.reference_rules[1].wsc==2
    assert ds.catalogue.users['empty']['teams']==frozenset()


def test_review_repeat_counts_include_expired_same_scope():
    from src.research.review import ReviewMemory,SimulatedReviewer,review_proposals
    c=Catalogue({'u':{'uid':'u'}},{'r':{'rid':'r'}},('read',));e=Evaluator(c)
    memory=ReviewMemory(ttl=1);proposal=Proposal('add',Rule((),frozenset({'read'})))
    review_proposals([proposal],(),e,SimulatedReviewer(0),memory,1,feedback=False,reuse=False)
    _,_,stats=review_proposals([proposal],(),e,SimulatedReviewer(0),memory,2,feedback=False,reuse=False)
    assert stats['review_repeated']==1 and len(stats['review_trace'][0]['scope_sha256'])==64


def test_rule_identity_is_independent_of_python_hash_seed():
    import os,subprocess,sys
    program="from src.research.model import Atom,Rule;print(Rule((Atom('subject','teams','superset_any',(frozenset({'a','b','c','d','e','f'}),)),),frozenset({'read'})).rule_id)"
    ids=[subprocess.check_output([sys.executable,'-c',program],env=dict(os.environ,PYTHONHASHSEED=str(seed))).strip() for seed in [1,2]]
    assert ids[0]==ids[1]


def test_native_resource_failure_retains_timeout_status():
    from src.research.baselines import ProcessFailure,require_success
    with pytest.raises(ProcessFailure) as error:
        require_success(dict(status='timeout',returncode=-9),'native stage')
    assert error.value.status=='timeout'


def test_feature_generator_acl_is_verified(tmp_path):
    from src.research.baselines import verify_acl_csv
    c=Catalogue({'u':{'uid':'u'}},{'r':{'rid':'r'}},('read',));e=Evaluator(c)
    p=tmp_path/'acl.csv';p.write_text('Subject,Resource,Action\nu,r,read\n')
    assert verify_acl_csv(p,e,1)['status']=='matched'
    with pytest.raises(ValueError):verify_acl_csv(p,e,0)


def test_native_empty_constant_differs_from_source_empty_token():
    from src.research.evaluate import condition
    c=Catalogue({}, {}, ('read',),abac_empty_set_compat=True)
    empty=Atom('subject','missing','superset_any',(frozenset(),))
    token=Atom('subject','missing','superset_any',(frozenset({''}),))
    assert condition(empty,None,c) and not condition(token,None,c)
    assert Rule((empty,),frozenset({'read'})).wsc==1
    assert Rule((token,),frozenset({'read'})).wsc==2


def test_resource_timeout_stops_nested_new_session(tmp_path):
    import psutil,sys
    from src.research.baselines import run_process
    pid_file=tmp_path/'child.pid'
    program="import subprocess,sys,time,pathlib; child=subprocess.Popen([sys.executable,'-c','import time;time.sleep(20)'],start_new_session=True);pathlib.Path("+repr(str(pid_file))+").write_text(str(child.pid));time.sleep(20)"
    result=run_process([sys.executable,'-c',program],tmp_path/'process',timeout=.5)
    assert result['status']=='timeout'
    try:assert psutil.Process(int(pid_file.read_text())).status()==psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:pass


def test_iyer_graph_update_matches_fresh_on_multistep_two_actions(tmp_path):
    from src.research.miners import IyerPatternMiner
    from src.research.protocol import observations
    ds=parse(write(tmp_path,'''class(Doctor; ; patients:Patient*)
class(Patient; ; doctor:Doctor)
class(Record; ; patient:Patient)
object(Doctor; id=d; patients={p})
object(Doctor; id=e; patients={})
object(Patient; id=p; doctor=d)
object(Record; id=r; patient=p)
rule(Doctor; ; Record; ; id = patient.doctor.id; {read write})
'''))
    inc=IyerPatternMiner(ds.catalogue,complete_acl=True,max_length=3)
    truth=Evaluator(ds.catalogue).policy(ds.reference_rules)
    inc.fit(observations(inc.evaluator,truth))
    changed=deepcopy(ds.catalogue);changed.nodes['p']['doctor']='e';changed.graph_version='1'
    e=Evaluator(changed);truth=e.policy(ds.reference_rules);obs=observations(e,truth,1)
    inc.update(obs,changed,now=1,changed_fields=['doctor'])
    fresh=IyerPatternMiner(changed,complete_acl=True,max_length=3);fresh.fit(obs,now=1)
    assert inc.index.coverage==fresh.index.coverage
    assert inc.evaluator.policy(inc.rules)==fresh.evaluator.policy(fresh.rules)==truth
