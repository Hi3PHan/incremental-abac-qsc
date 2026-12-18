from copy import deepcopy
from itertools import product
from pathlib import Path
import tempfile
import unittest
import subprocess
import sys
from unittest.mock import patch

from src.incremental.extracted_json import ExtractionInputError
from src.incremental.json_semantics import (
    JsonPolicyEvaluator, audit_source, check_constraint, evaluate_expression,
    validate_expression, canonical, digest,
)
from src.incremental.json_mining import (
    FrozenJsonPolicy, JsonEvolutionScenario, JsonIncrementalExperiment, compile_permissions,
    encode_entities, materialize, read_document, run_json_mining, serialize_rule,
    split_policy, survival_rows, write_json,
)
from src.incremental.evolution import EvolutionConfig
from src.incremental.pipeline import PipelineConfig
from src.incremental.triage import TriageConfig
from src.incremental.policy import policy_semantics

ROOT=Path(__file__).resolve().parents[1]
EXAMPLE=ROOT/'docs/examples/json_mining'


def atom(path,values=None,op='IN',ref=None):
    return dict(attribute=path,operator=op,values=[] if ref else values,attribute_ref=ref)


def rule(identity,condition,actions=None,effect='Permit',**kwargs):
    return dict(id=identity,condition=condition,actions=actions or ['read'],effect=effect,**kwargs)


def tiny_catalogue():
    return dict(format='json-mining-catalogue-v1',
        subjects={f's{i}':dict(id=f's{i}',role='reader' if i<2 else 'editor') for i in range(4)},
        objects={f'o{i}':dict(id=f'o{i}',type='record' if i<2 else 'report') for i in range(4)},
        contexts=[dict(id='open',attributes=dict(active=True)),dict(id='closed',attributes=dict(active=False))],
        actions=['read','write'])


class JsonExpressionTests(unittest.TestCase):
    def test_all_comparison_boundaries_and_references(self):
        cases=[('LESS_THAN',1,2,True),('LESS_THAN',2,2,False),
               ('LESS_THAN_OR_EQUAL',2,2,True),('GREATER_THAN',2,2,False),
               ('GREATER_THAN',3,2,True),('GREATER_THAN_OR_EQUAL',2,2,True),
               ('EQUALS','a','a',True),('NOT_EQUALS','a','b',True)]
        for op,left,right,expected in cases:
            for ref in (None,'environment.limit'):
                expr=atom('subject.value',[right],op) if ref is None else atom('subject.value',op=op,ref=ref)
                with self.subTest(op=op,ref=ref):
                    validate_expression(expr)
                    self.assertIs(evaluate_expression(expr,{'value':left},{},{'limit':right}),expected)

    def test_membership_subset_and_types(self):
        for op,left,right,expected in [('IN',['a','b'],['b'],True),('NOT_IN','a',['b'],True),
            ('SUBSET',['a','b'],['a'],False),('SUBSET',[],['a'],True),
            ('IN',True,[1],False),('IN',1,['1'],False),('IN',1,[1.0],False)]:
            expr=atom('subject.x',right,op)
            self.assertIs(evaluate_expression(expr,{'x':left},{},{}),expected)
        self.assertFalse(evaluate_expression(atom('subject.x',[[True]],'EQUALS'),{'x':[1]},{},{}))

    def test_missing_data_and_three_valued_logic(self):
        missing=atom('subject.absent',[1],'EQUALS');true={'all':[]};false={'any':[]}
        self.assertIsNone(evaluate_expression(missing,{},{},{}))
        self.assertFalse(evaluate_expression({'all':[missing,false]},{},{},{}))
        self.assertTrue(evaluate_expression({'any':[missing,true]},{},{},{}))
        self.assertIsNone(evaluate_expression({'not':missing},{},{},{}))
        self.assertIsNone(evaluate_expression(atom('subject.x',[2],'LESS_THAN'),{'x':True},{},{}))
        self.assertIsNone(evaluate_expression(atom('subject.x',['a']),{'x':{'malformed':'a'}},{},{}))
        self.assertFalse(evaluate_expression(atom('object.code',[True],'EXISTS'),{},{},{}))
        self.assertTrue(evaluate_expression(atom('object.code',[False],'EXISTS'),{},dict(code=None),{}))

    def test_ownership_and_nested_context(self):
        expr=atom('object.owner',op='EQUALS',ref='subject.id')
        self.assertTrue(evaluate_expression(expr,{'id':'s1'},{'owner':'s1'},{}))
        self.assertFalse(evaluate_expression(expr,{'id':'s2'},{'owner':'s1'},{}))
        self.assertTrue(evaluate_expression(atom('environment.system.active',[True],'EQUALS'),{},{},{'system':{'active':True}}))

    def test_invalid_expressions_are_rejected(self):
        for expr in [atom('who',[1]),atom('object.x',['unknown'],'LESS_THAN'),
                     atom('object.x',[1],'EXISTS'),atom('object.x',[]),
                     {'all':'not an array'},dict(atom('object.x',[1]),extra=True),
                     dict(atom('object.x',ref='subject.x'),values=[1])]:
            with self.subTest(expr=expr),self.assertRaises(ExtractionInputError): validate_expression(expr)

    def test_no_implicit_combining_priority(self):
        permit=rule(1,{'all':[]});deny=rule(2,atom('subject.blocked',[True],'EQUALS'),effect='Deny')
        evaluator=JsonPolicyEvaluator([permit,deny])
        self.assertEqual('Conflict',evaluator.decide({'blocked':True},{},{},'read').status)
        self.assertEqual('Indeterminate',evaluator.decide({},{},{},'read').status)
        permit['exclude']=[2]
        evaluator=JsonPolicyEvaluator([permit,deny])
        self.assertEqual('Deny',evaluator.decide({'blocked':True},{},{},'read').status)
        self.assertEqual('Permit',evaluator.decide({'blocked':False},{},{},'read').status)
        deny['condition']={'all':[]}
        self.assertEqual('Permit',evaluator.decide({'blocked':False},{},{},'read').status)

    def test_action_pairing_and_exception_action_scope(self):
        permit=rule(1,{'all':[]},['update','assign'],action_conditions={'update':atom('object.type',['score'])})
        self.assertEqual('Deny',JsonPolicyEvaluator([permit]).decide({},dict(type='grade'),{},'update').status)
        deny=rule(2,{'all':[]},['update'],effect='Deny',action_conditions={'update':atom('object.type',['grade'])})
        permit['exclude']=[2]
        self.assertEqual('Permit',JsonPolicyEvaluator([permit,deny]).decide({},dict(type='score'),{},'update').status)


class JsonAuditAndAdapterTests(unittest.TestCase):
    def test_all_100_rows_and_known_source_repairs(self):
        rules,constraints,audit,manifest=audit_source(EXAMPLE/'source.json',EXAMPLE/'repairs.json')
        self.assertEqual((94,6,100),(len(rules),len(constraints),len(audit)))
        self.assertEqual(14,sum(r['effect']=='Deny' for r in rules))
        by_id={r['id']:r for r in rules}
        self.assertEqual(['view','download'],by_id[42]['actions'])
        self.assertNotIn(99,by_id)
        self.assertIn(23,[c['id'] for c in constraints if c['kind']=='obligation'])
        self.assertIn(88,[r['id'] for r in rules if 'NOT_IN' in canonical(r)])
        self.assertTrue(all(a['raw'] and a['reason'] and a['status']=='resolved_for_simulation' for a in audit))

    def test_tampered_source_and_unresolved_audit_block(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp=Path(tmp);source=read_document(EXAMPLE/'source.json');manifest=read_document(EXAMPLE/'repairs.json')
            source[0]['policy_text']='Changed'
            write_json(tmp/'source.json',source)
            with self.assertRaises(ExtractionInputError): audit_source(tmp/'source.json',EXAMPLE/'repairs.json')
            source=read_document(EXAMPLE/'source.json');write_json(tmp/'source.json',source)
            manifest['rows'][0]['kind']='unresolved';write_json(tmp/'manifest.json',manifest)
            with self.assertRaises(ExtractionInputError): audit_source(tmp/'source.json',tmp/'manifest.json')

    def test_integrity_and_numeric_source_boundaries(self):
        rules,constraints,*_=audit_source(EXAMPLE/'source.json',EXAMPLE/'repairs.json')
        c={c['id']:c for c in constraints}
        self.assertFalse(check_constraint(c[75],{},dict(type='project',instructor_count=3),{}))
        self.assertTrue(check_constraint(c[75],{},dict(type='project',instructor_count=2),{}))
        self.assertFalse(check_constraint(c[23],{},dict(type='transcript',revised_by_academic_head=True),{}))
        self.assertTrue(check_constraint(c[23],{},dict(type='transcript',revised_by_academic_head=True,revision_reason='fix'),{}))
        obj=dict(type='agreement',system='visiting',valid=True)
        self.assertFalse(check_constraint(c[99],{},obj,{}))
        obj['contract_number']='X';self.assertTrue(check_constraint(c[99],{},obj,{}))
        schedule=dict(type='class_schedule',system='ais',start_minute=420,end_minute=1045)
        self.assertTrue(check_constraint(c[68],{},schedule,{}))
        schedule['end_minute']=1046;self.assertFalse(check_constraint(c[68],{},schedule,{}))
        e=JsonPolicyEvaluator([r for r in rules if r['id'] in (95,96)])
        self.assertFalse(e.decide(dict(role='visiting_lecturer',retired=False,teaching_hours=280),{}, {},'teach').deny_ids)
        self.assertEqual((95,),e.decide(dict(role='visiting_lecturer',retired=False,teaching_hours=281),{}, {},'teach').deny_ids)
        self.assertFalse(e.decide(dict(role='visiting_lecturer',retired=True,teaching_hours=560),{}, {},'teach').deny_ids)
        self.assertEqual((96,),e.decide(dict(role='visiting_lecturer',retired=True,teaching_hours=561),{}, {},'teach').deny_ids)

    def test_acl_preserves_exact_permission_sets_without_cross_product(self):
        permissions={('s0','o0','read'),('s1','o1','read'),('s0','o1','write')}
        catalogue=tiny_catalogue();users=encode_entities(catalogue['subjects'],'uid');objects=encode_entities(catalogue['objects'],'rid')
        self.assertEqual(permissions,policy_semantics(compile_permissions(permissions),users,objects))
        encoded=encode_entities({'x':dict(id='x',tags=[True,1,'1'])},'uid')
        self.assertEqual(frozenset(['true','1','"1"']),encoded['x']['tags'])
        validate_expression(atom('subject.completed',[],'SUBSET'))

    def test_materialization_conflict_unknown_and_constraints(self):
        cat=tiny_catalogue();allow=rule(1,{'all':[]});deny=rule(2,{'all':[]},effect='Deny')
        _,_,verification=materialize([allow,deny],[],cat)
        self.assertTrue(any(i['kind']=='Conflict' for i in verification['issues']))
        _,_,verification=materialize([rule(1,atom('object.absent',[1]))],[],cat)
        self.assertTrue(any(i['kind']=='Indeterminate' for i in verification['issues']))
        bad=dict(id=9,kind='integrity',when={'all':[]},require=atom('object.absent',[True],'EXISTS'))
        _,_,verification=materialize([allow],[bad],cat)
        self.assertTrue(any(i['kind']=='constraint_violation' for i in verification['issues']))
        with self.assertRaises(ExtractionInputError): materialize([allow],[],cat,max_queries=1)
        cat['contexts'][0]['id']='../escape'
        with self.assertRaises(ExtractionInputError): materialize([allow],[],cat)

    def test_split_deduplicates_semantics_not_only_text_and_is_reproducible(self):
        coverage={'1':{('open','s0','o0','read')},'2':{('open','s0','o0','read')},
                  '3':{('open','s1','o1','read')},'4':{('closed','s0','o0','read')}}
        base,targets=split_policy(coverage)
        self.assertEqual((base,targets),split_policy(coverage))
        self.assertEqual(3,len(base)+len(targets))
        self.assertTrue(all(t['delta'] for t in targets))
        for g in base+targets:
            if '1' in g['source_ids']: self.assertIn('2',g['source_ids'])

    def test_recovery_requires_all_contexts_and_right_censoring(self):
        target=dict(id='g',source_ids=['1'],delta={('open','s','o','read'),('closed','s','o','read')})
        snapshots={'open':[set(),set(),{('s','o','read')}, {('s','o','read')}],
                   'closed':[set(),set(),set(),set()]}
        row=survival_rows([target],snapshots,4)[0]
        self.assertEqual((False,1,None),(row['event'],row['duration'],row['first_recovery_batch']))
        snapshots['closed'][3]={('s','o','read')}
        row=survival_rows([target],snapshots,4)[0]
        self.assertEqual((True,1,3),(row['event'],row['duration'],row['first_recovery_batch']))

    def test_kaplan_meier_event_censor_ties_and_all_censored(self):
        from src.incremental.json_survival import kaplan_meier
        rows=[dict(duration=0,event=True),dict(duration=1,event=True),
              dict(duration=1,event=False),dict(duration=2,event=False)]
        km=kaplan_meier(rows,2)
        self.assertEqual(3,km['curve'][1]['at_risk'])
        self.assertEqual(.5,km['curve'][1]['not_yet_recovered'])
        self.assertEqual(1.25,km['rmst'])
        self.assertEqual(1,km['median'])
        km=kaplan_meier([dict(duration=5,event=False)]*3,5)
        self.assertEqual(5,km['rmst'])
        self.assertIsNone(km['median'])
        self.assertEqual([],kaplan_meier([],5)['curve'])
        km=kaplan_meier([dict(duration=0,event=True)],5)
        self.assertEqual(0,km['rmst'])
        with self.assertRaises(ValueError):
            kaplan_meier([dict(duration=1,event=False)],5)

    def test_same_tape_legacy_miner_proposes_and_contexts_are_isolated(self):
        cat=tiny_catalogue()
        conditions=[{'all':[atom('subject.role',[role]),atom('object.type',[typ]),atom('environment.active',[True],'EQUALS')]}
                    for role,typ in product(['reader','editor'],['record','report'])]
        rules=[rule(i,c) for i,c in enumerate(conditions)]
        coverage,contexts,v=materialize(rules,[],cat);self.assertFalse(v['issues'])
        base,targets=split_policy(coverage);base_cover=set().union(*(g['coverage'] for g in base))
        scenario=JsonEvolutionScenario(cat,'open',base_cover,targets,contexts['open'],EvolutionConfig(total_batches=6,requests_per_batch=80))
        cfg=PipelineConfig(triage=TriageConfig(min_support=2,min_batches=1),semantic_subsumption=True)
        local=JsonIncrementalExperiment(scenario,cfg);a=local.run()
        from dataclasses import replace
        global_run=JsonIncrementalExperiment(scenario,replace(cfg,maintenance_mode='global_recompute'));global_run.run()
        self.assertEqual(local.snapshots,global_run.snapshots)
        self.assertTrue(any(b.reviewed>0 for b in a.batches))
        self.assertTrue(any(b.approved>0 for b in a.batches))
        self.assertFalse(any('target' in k or 'source' in k for data in scenario.users.values() for k in data))
        closed=JsonEvolutionScenario(cat,'closed',base_cover,targets,contexts['closed'],EvolutionConfig(total_batches=3))
        self.assertFalse(closed.base_permissions)
        self.assertFalse(closed.reference)
        records1=scenario.generate_batch(2,scenario.initial_policy(),0)
        records2=scenario.generate_batch(2,a.current_rules,1)
        self.assertEqual([r.request.permission for r in records1],[r.request.permission for r in records2])

    def test_export_is_scoped_and_keeps_deny_guards(self):
        cat=tiny_catalogue();permissions={('s0','o0','read')}
        document=dict(catalogue_sha256=digest(cat),context_id='open',environment={'active':True},
            rules=[serialize_rule(r) for r in compile_permissions(permissions)],constraints=[],
            deny_rules=[rule(9,atom('subject.role',['editor']),effect='Deny')])
        frozen=FrozenJsonPolicy(document,cat)
        self.assertEqual('Permit',frozen.decide('s0','o0','read'))
        self.assertEqual('Deny',frozen.decide('s2','o0','read'))
        with self.assertRaises(ExtractionInputError): frozen.decide('new-subject','o0','read')
        changed=deepcopy(cat);changed['subjects']['s0']['role']='editor'
        with self.assertRaises(ExtractionInputError): FrozenJsonPolicy(document,changed)

    def test_unresolved_audit_writes_all_rows_and_never_calls_miner(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp=Path(tmp);manifest=read_document(EXAMPLE/'repairs.json')
            manifest['rows'][0]['kind']='unresolved';write_json(tmp/'repairs.json',manifest)
            with patch.object(JsonIncrementalExperiment,'run') as miner:
                with self.assertRaises(ExtractionInputError):
                    run_json_mining(EXAMPLE/'source.json',tmp/'repairs.json',EXAMPLE/'catalogue.json',tmp/'out')
                miner.assert_not_called()
            audit=read_document(tmp/'out/audit.json')
            self.assertEqual(100,len(audit))
            self.assertEqual('needs_correction',audit[0]['status'])
            self.assertEqual('blocked',read_document(tmp/'out/summary.json')['status'])

    def test_cli_modes_validate_incompatible_options(self):
        entry=str(ROOT/'experiments/run_incremental.py')
        for flags in [['--input-mode','json-mine'],
                      ['--input-mode','json-integrate'],
                      ['--input-mode','log','--input-json',str(EXAMPLE/'source.json')],
                      ['--catalogue-json',str(EXAMPLE/'catalogue.json')]]:
            with self.subTest(flags=flags):
                result=subprocess.run([sys.executable,entry,*flags],capture_output=True,text=True)
                self.assertNotEqual(0,result.returncode)
                self.assertNotIn('Traceback',result.stderr)

    def test_cli_json_mining_runs_all_baselines_and_exports_survival(self):
        cat=tiny_catalogue()
        conditions=[{'all':[atom('subject.role',[role]),atom('object.type',[typ]),
                            atom('environment.active',[True],'EQUALS')]}
                    for role,typ in product(['reader','editor'],['record','report'])]
        replacements=[rule(i,c) for i,c in enumerate(conditions)]
        source=[dict(id=i,policy_text=f'Fixture rule {i}',rule=dict(effect='Permit',actions=['read'],
                    subjects=[],objects=[],constraints=[])) for i in range(4)]
        repairs=dict(format='json-mining-repairs-v1',source_sha256=digest(source),
            rows=[dict(id=i,raw_sha256=digest(raw),kind='authorization',reason='Explicit test fixture',
                       replacement=replacements[i]) for i,raw in enumerate(source)])
        with tempfile.TemporaryDirectory() as tmp:
            tmp=Path(tmp)
            for name,document in [('source',source),('repairs',repairs),('catalogue',cat)]:
                write_json(tmp/f'{name}.json',document)
            for profile in ('baseline','evidence-v2'):
                out=tmp/profile
                command=[sys.executable,str(ROOT/'experiments/run_incremental.py'),'--input-mode','json-mine',
                    '--mining-profile',profile,'--input-json',str(tmp/'source.json'),'--repairs-json',str(tmp/'repairs.json'),
                    '--catalogue-json',str(tmp/'catalogue.json'),'--batches','5','--requests','50','--output',str(out)]
                result=subprocess.run(command,capture_output=True,text=True)
                self.assertEqual(0,result.returncode,result.stderr)
                summary=read_document(out/'summary.json')
                self.assertEqual('complete',summary['status'])
                self.assertEqual(set(['local','global_recompute','unchanged']),set(summary['results']))
                self.assertTrue(all(r['equal'] for r in read_document(out/'equivalence.json')))
                self.assertTrue((out/'REVIEW_PRECISION_RECOVERY.md').is_file())
                self.assertTrue((out/'local/kaplan_meier.json').is_file())
                FrozenJsonPolicy(read_document(out/'open/local/policy.json'),read_document(out/'catalogue.json'))
                self.assertTrue(all(b['records']==50 for b in read_document(out/'open/local/batches.json')))
            self.assertEqual(read_document(tmp/'baseline/open/tape.json'),read_document(tmp/'evidence-v2/open/tape.json'))
            self.assertEqual(read_document(tmp/'baseline/split.json'),read_document(tmp/'evidence-v2/split.json'))


if __name__=='__main__': unittest.main()
