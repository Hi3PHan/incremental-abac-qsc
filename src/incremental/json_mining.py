"""Audited JSON -> finite ACL -> unchanged incremental graph/miner experiment.

The oracle knows the source policy; discovery sees only ordinary attributes and
synthetic decision records. Each context owns its graphs, cache and policy.
"""
from __future__ import annotations
from collections import defaultdict
from copy import deepcopy
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path
import math
import random
import re
import hashlib
from time import perf_counter

from .evolution import EvolutionScenario, EvolutionConfig
from .extracted_json import ExtractionInputError, read_document
from .json_semantics import (JsonPolicyEvaluator, audit_source, canonical, digest,
                             check_constraint, evaluate_expression)
from .metrics import HeldoutRecoveryTracker
from .models import AuthorizationRequest, AuthorizationDecisionRecord, Decision, GroundTruthLabel
from .policy import PolicyRule, policy_semantics
from .pipeline import IncrementalExperiment, PipelineConfig
from .candidates import CandidateConfig
from .json_survival import kaplan_meier
from src.abac_parser import Constraint


def write_json(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    import json
    def encode(value):
        if isinstance(value, (set, frozenset)):
            return sorted(value)
        raise TypeError(f'unsupported output type: {type(value).__name__}')
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False,
                              default=encode)+'\n',encoding='utf-8')


def encode_entities(entities, key):
    """Typed categorical tokens avoid legacy str(True)/str(1) conflation."""
    out={}
    for identity, attrs in entities.items():
        encoded={}
        for name,value in attrs.items():
            if name in ('id','uid','rid'): continue
            encoded[name]=(frozenset(canonical(v) for v in value) if isinstance(value,list) else canonical(value))
        encoded[key]=identity
        out[identity]=encoded
    return out


def compile_permissions(permissions, prefix='acl'):
    groups=defaultdict(set)
    for s,o,a in permissions: groups[(s,a)].add(o)
    return [PolicyRule(rule_id=f'{prefix}:{digest([s,a,sorted(objects)])[:16]}',
                       subject_conditions=(('uid',frozenset([s])),),
                       object_conditions=(('rid',frozenset(objects)),),
                       actions=frozenset([a]), source='json-finite-acl')
            for (s,a),objects in sorted(groups.items())]


def serialize_rule(rule):
    return dict(rule_id=rule.rule_id,subject_conditions={k:sorted(v) for k,v in rule.subject_conditions},
                object_conditions={k:sorted(v) for k,v in rule.object_conditions},actions=sorted(rule.actions),
                constraints=[asdict(c) for c in rule.constraints],source=rule.source)


class FrozenJsonPolicy:
    """Evaluate an exported policy only on its verified catalogue and context."""
    def __init__(self, document, catalogue):
        validate_catalogue(catalogue)
        if document.get('catalogue_sha256') != digest(catalogue):
            raise ExtractionInputError('exported policy belongs to a different catalogue snapshot')
        contexts={c['id']:c['attributes'] for c in catalogue['contexts']}
        self.context_id=document['context_id']
        if canonical(contexts.get(self.context_id)) != canonical(document['environment']):
            raise ExtractionInputError('exported policy context mismatch')
        self.catalogue=deepcopy(catalogue)
        self.environment=deepcopy(document['environment'])
        self.guards=JsonPolicyEvaluator(document['deny_rules'])
        self.constraints=deepcopy(document['constraints'])
        self.rules=[PolicyRule(rule_id=r['rule_id'],
            subject_conditions=tuple((k,frozenset(v)) for k,v in sorted(r['subject_conditions'].items())),
            object_conditions=tuple((k,frozenset(v)) for k,v in sorted(r['object_conditions'].items())),
            actions=frozenset(r['actions']),constraints=tuple(Constraint(**c) for c in r['constraints']),
            source=r['source']) for r in document['rules']]
        self.permissions=policy_semantics(self.rules,encode_entities(catalogue['subjects'],'uid'),
                                          encode_entities(catalogue['objects'],'rid'))
        if document.get('reference_aliases'):
            from .json_balanced import reference_aliases
            self.permissions=policy_semantics(self.rules,reference_aliases(encode_entities(catalogue['subjects'],'uid')),
                                              encode_entities(catalogue['objects'],'rid'))

    def decide(self,subject_id,object_id,action):
        if subject_id not in self.catalogue['subjects'] or object_id not in self.catalogue['objects']:
            raise ExtractionInputError('request is outside the verified catalogue')
        subject=self.catalogue['subjects'][subject_id];resource=self.catalogue['objects'][object_id]
        if any(check_constraint(c,subject,resource,self.environment) is not True for c in self.constraints):
            return 'Indeterminate'
        guard=self.guards.decide(subject,resource,self.environment,action)
        if guard.status=='Indeterminate':
            return 'Indeterminate'
        if guard.deny_ids:
            return 'Deny'
        return 'Permit' if (subject_id,object_id,action) in self.permissions else 'Deny'


def validate_catalogue(catalogue):
    if not isinstance(catalogue, dict) or catalogue.get('format')!='json-mining-catalogue-v1':
        raise ExtractionInputError('unsupported catalogue format')
    canonical(catalogue)
    for name in ('subjects','objects'):
        if not isinstance(catalogue.get(name),dict) or not catalogue[name]:
            raise ExtractionInputError(f'{name} must be nonempty')
        for identity, attrs in catalogue[name].items():
            if not isinstance(identity,str) or not identity or not isinstance(attrs,dict) or attrs.get('id')!=identity:
                raise ExtractionInputError(f'{name}: entity id/attributes mismatch')
    contexts=catalogue.get('contexts')
    if not isinstance(contexts, list) or not contexts or any(not isinstance(c,dict) or
            not isinstance(c.get('id'),str) or not re.fullmatch(r'[A-Za-z0-9_-]+',c['id']) for c in contexts):
        raise ExtractionInputError('context ids must be nonempty safe directory names')
    if len({c['id'] for c in contexts})!=len(contexts):
        raise ExtractionInputError('contexts must be nonempty and have unique ids')
    if any(not isinstance(c.get('attributes'),dict) for c in contexts):
        raise ExtractionInputError('context attributes must be objects')


def materialize(rules, constraints, catalogue, max_queries=2_000_000):
    validate_catalogue(catalogue)
    evaluator=JsonPolicyEvaluator(rules)
    actions=sorted(evaluator.by_action)
    count=len(catalogue['subjects'])*len(catalogue['objects'])*len(actions)*len(catalogue['contexts'])
    if count>max_queries:
        raise ExtractionInputError(f'finite verification requires {count} queries; limit={max_queries}; no truncation allowed')
    coverage={canonical(r['id']):set() for r in rules if r['effect']=='Permit'}
    contexts={};issues=[];constraint_checks=0
    for context in catalogue['contexts']:
        cid=context['id'];env=context['attributes'];allowed=set();denied=set()
        for s,o in product(catalogue['subjects'],catalogue['objects']):
            sa,oa=catalogue['subjects'][s],catalogue['objects'][o]
            for constraint in constraints:
                valid=check_constraint(constraint,sa,oa,env);constraint_checks+=1
                if valid is not True:
                    issues.append(dict(kind='constraint_violation' if valid is False else 'constraint_indeterminate',
                                       context=cid,subject=s,object=o,source_id=constraint['id']))
            for action in actions:
                decision=evaluator.decide(sa,oa,env,action);q=(s,o,action)
                if decision.status in ('Conflict','Indeterminate'):
                    issues.append(dict(kind=decision.status,context=cid,query=q,**asdict(decision)))
                elif decision.status=='Permit':
                    allowed.add(q)
                    for rid in decision.permit_ids: coverage[canonical(rid)].add((cid,*q))
                if decision.deny_ids: denied.add(q)
        contexts[cid]=dict(allowed=allowed,denied=denied,environment=env)
    return coverage,contexts,dict(queries=count,constraint_checks=constraint_checks,issues=issues)


def split_policy(coverage, seed=42, fraction=.2):
    if not 0<=fraction<=1:
        raise ExtractionInputError('holdout fraction must be between zero and one')
    grouped={}
    for source_id,cover in sorted(coverage.items()):
        key=tuple(sorted(cover))
        group=grouped.setdefault(key,dict(id=digest(key)[:16],source_ids=[],coverage=set(cover)))
        group['source_ids'].append(source_id)
    groups=sorted(grouped.values(),key=lambda g:g['id'])
    eligible=[g for g in groups if g['coverage']]
    shuffled=list(eligible);random.Random(seed).shuffle(shuffled)
    chosen={g['id'] for g in shuffled[:math.ceil(len(eligible)*fraction)]} if eligible else set()
    base=[g for g in groups if g['id'] not in chosen]
    targets=[g for g in shuffled if g['id'] in chosen]
    # Restore redundant targets; they cannot be measured as missing permissions.
    while True:
        base_cover=set().union(*(g['coverage'] for g in base)) if base else set()
        redundant=[g for g in targets if not (g['coverage']-base_cover)]
        if not redundant: break
        base.extend(redundant);targets=[g for g in targets if g not in redundant]
    for g in targets: g['delta']=g['coverage']-base_cover
    return base,targets


class JsonEvolutionScenario(EvolutionScenario):
    """Compatible scenario with an immutable, pre-generated permission tape."""
    def __init__(self, catalogue, cid, base_cover, targets, context, config):
        users=encode_entities(catalogue['subjects'],'uid');objects=encode_entities(catalogue['objects'],'rid')
        self.context_id=cid;self.environment=deepcopy(context['environment'])
        self.reference=context['allowed'];self.forbidden=context['denied']
        self.source_targets=[]
        self.base_permissions={tuple(q[1:]) for q in base_cover if q[0]==cid}
        for target in targets:
            delta={tuple(q[1:]) for q in target['delta'] if q[0]==cid}
            if delta:
                self.source_targets.append(dict(id=target['id'],source_ids=target['source_ids'],
                    activation_batch=2,semantics=delta))
        super().__init__(users,objects,compile_permissions(self.base_permissions,'p0'),[],replace(config,fixed_request_tape=True))
        self.actions=sorted({q[2] for q in context['allowed']|context['denied']} | {'__unknown_action__'})
        # Include ordinary actions with no Permit in this context as negative examples.
        self.actions=sorted(set(self.actions)|set(catalogue.get('actions',[])))
        self.universe=list(product(self.users,self.objects,self.actions))
        self._truth_rules={}
        self._truth_sets={}
        for batch in range(config.total_batches):
            truth=set(self.base_permissions)
            for target in self.source_targets:
                if batch>=target['activation_batch']: truth.update(target['semantics'])
            self._truth_sets[batch]=truth
            self._truth_rules[batch]=compile_permissions(truth,'reference')
        self.tape=[]
        universe=set(self.universe)
        for batch in range(config.total_batches):
            truth=self._truth_sets[batch]
            valid=sorted(truth);invalid=sorted(universe-truth)
            unmet=sorted(truth-self.base_permissions);covered=sorted(truth & self.base_permissions)
            invalid_count=round(config.requests_per_batch*config.invalid_request_fraction)
            valid_count=config.requests_per_batch-invalid_count
            focus=min(valid_count,round(valid_count*config.unmet_focus_fraction)) if unmet else 0
            permissions=self._sample(unmet,focus)
            permissions.extend(self._sample(covered or valid,valid_count-focus))
            permissions.extend(self._sample(invalid,invalid_count))
            self.random.shuffle(permissions)
            self.tape.append(tuple(permissions))

    def ground_truth_rules(self,batch_id):
        return self._truth_rules.get(batch_id,self.base_rules)

    def generate_batch(self,batch_id,current_rules,policy_version,semantic_cache=None):
        current=(semantic_cache.policy(current_rules,self.users,self.objects) if semantic_cache else
                 policy_semantics(current_rules,self.users,self.objects))
        truth=self._truth_sets[batch_id];records=[]
        for offset,q in enumerate(self.tape[batch_id]):
            s,o,a=q;permit=q in current;valid=q in truth
            label=(GroundTruthLabel.VALID_PERMIT if valid else GroundTruthLabel.OVER_PERMIT) if permit else (
                GroundTruthLabel.UNMET_DEMAND if valid else GroundTruthLabel.CORRECT_DENY)
            request=AuthorizationRequest(f'{self.context_id}:b{batch_id}:r{offset}',batch_id,
                batch_id*1_000_000+offset,s,o,a,deepcopy(self.users[s]),deepcopy(self.objects[o]),
                dict(source='json-policy-simulation',context_id=self.context_id,**self.environment))
            records.append(AuthorizationDecisionRecord(request,Decision.PERMIT if permit else Decision.DENY,
                                                      policy_version,(),label))
        return records


class JsonIncrementalExperiment(IncrementalExperiment):
    """Only source-group reporting and post-update checks specialize the old flow."""
    def __init__(self,scenario,config,*,profile='baseline',trace_details=True):
        from .json_improvements import StructuredEvidenceGate, PROFILES
        from .json_balanced import BalancedDiscovery, CatalogueSemantics, VARIANTS, reference_aliases
        if profile not in PROFILES:
            raise ExtractionInputError(f'unknown JSON mining profile: {profile}')
        self.profile=profile
        options=VARIANTS.get(profile)
        if options and options.grammar:
            scenario=deepcopy(scenario)
            scenario.users=reference_aliases(scenario.users)
        self.balanced=BalancedDiscovery(options,scenario.users,scenario.objects) if options else None
        self.audit_semantics=CatalogueSemantics(scenario.users,scenario.objects)
        self.trace_details=trace_details
        self.candidate_stages=[]
        self.permission_trace=[]
        self.record_trace=[]
        self._stage_covers={}
        self._stage_seen=set()
        self._observed=set();self._gate_seen=set();self._triage_seen=set()
        self._raw_parents=[];self._admitted=[]
        self._permission_first_recovery={}
        self._feedback_before_batch=set()
        self.evidence_gate=(StructuredEvidenceGate(scenario.users,scenario.objects,scenario.forbidden)
                            if profile!='baseline' else None)
        self.guard_screen=[]
        self._screen_keys=set()
        self._batch_id=0
        super().__init__(scenario,config)
        self.holdout_targets=[dict(target_id=t['id'],injection_batch=t['activation_batch'],semantics=frozenset(t['semantics']))
                              for t in scenario.source_targets]
        self.recovery=HeldoutRecoveryTracker([(t['injection_batch'],t['semantics']) for t in self.holdout_targets])
        self.snapshots=[]
        if self.balanced and self.balanced.relational:
            self.balanced.relational.apply_policy_transaction(self.current_rules,self.policy_version)

    def _discovery_denials(self,denied,batch_id):
        self._admitted=self.evidence_gate.process(denied,batch_id) if self.evidence_gate else denied
        return self._admitted

    def _merge_candidates(self,static,patterns):
        candidates=super()._merge_candidates(static,patterns)
        self._raw_parents=candidates
        self._audit_candidates('generated',candidates,self._batch_id)
        if self.profile=='baseline':
            return candidates
        kept=[]
        for candidate in candidates:
            invalid=self._rule_semantics(candidate.rule) & self.scenario.forbidden
            if not invalid:
                kept.append(candidate)
            else:
                key=(self._batch_id,candidate.candidate_id)
                if key not in self._screen_keys:
                    self.guard_screen.append(dict(batch_id=self._batch_id,candidate_id=candidate.candidate_id,
                                                  source=candidate.source,known_deny_witness=min(invalid)))
                    self._screen_keys.add(key)
        self._audit_candidates('after_deny',kept,self._batch_id)
        return kept

    def _prepare_candidates(self,candidates,current,batch_id):
        if not self.balanced:
            return candidates
        active=self._active_demand_records()
        extra=self.balanced.extra(self._raw_parents,self._admitted,active,self.current_rules,current,
            self.feedback.active(batch_id),self.scenario.forbidden,batch_id,self.policy_version)
        self._audit_candidates('extra_generated',extra,batch_id)
        # Additional proposals and persisted proposals must also pass fixed Deny.
        pool=self.balanced.prepare([*candidates,*extra],active,current,batch_id)
        self._audit_candidates('prepared',pool,batch_id)
        kept=[]
        for c in pool:
            invalid=self.audit_semantics.cover(c.rule) & self.scenario.forbidden
            if invalid:
                self.guard_screen.append(dict(batch_id=batch_id,candidate_id=c.candidate_id,source=c.source,
                                              known_deny_witness=min(invalid)))
            else:kept.append(c)
        self._audit_candidates('prepared_after_deny',kept,batch_id)
        return kept

    def _audit_candidates(self,stage,candidates,batch_id):
        if stage=='before_feedback':
            self._feedback_before_batch=set(self.feedback.active(batch_id))
        if not self.trace_details:return
        covers=self._stage_covers.setdefault((batch_id,stage),{})
        for rank,c in enumerate(candidates,1):
            cover=self.audit_semantics.cover(c.rule)
            covers[c.candidate_id]=cover
            key=(batch_id,stage,c.candidate_id)
            if key in self._stage_seen:continue
            self._stage_seen.add(key)
            self.candidate_stages.append(dict(batch=batch_id,stage=stage,candidate_id=c.candidate_id,
                source=c.source,rank=rank,rule=serialize_rule(c.rule),semantic_size=len(cover)))

    def _observe_batch(self,records,discovery_denied,promoted,batch_id):
        self._observed.update(r.request.permission for r in records)
        self._gate_seen.update(r.request.permission for r in discovery_denied)
        self._triage_seen.update(r.request.permission for r in promoted)
        if not self.trace_details:return
        gate_ids={r.request.request_id for r in discovery_denied}
        triage_ids={r.request.request_id for r in promoted}
        # Include historical promotions without fabricating new request timestamps.
        unique={r.request.request_id:r for r in [*records,*discovery_denied,*promoted]}
        for rid,r in sorted(unique.items()):
            self.record_trace.append(dict(batch=batch_id,request_id=rid,request_batch=r.request.batch_id,
                permission=r.request.permission,decision=r.decision.value,gate=rid in gate_ids,triage=rid in triage_ids))

    def _after_review(self,review,batch_id):
        if self.balanced:self.balanced.reviewed(review)

    def _order_review_candidates(self,candidates):
        if self.profile=='baseline':
            return candidates
        from .json_improvements import diverse_review_order
        if self.balanced:return self.balanced.order(candidates,self.config.review_top_k)
        return diverse_review_order(candidates,self.config.review_top_k)

    def _trace_holdouts(self,*,batch_id,current_after,**kwargs):
        if self.trace_details:
            self._trace_permission_stages(batch_id,current_after,kwargs)
        for target in self.scenario.source_targets:
            self.holdout_trace.append(dict(batch=batch_id,target_id=target['id'],source_ids=target['source_ids'],
                context=self.scenario.context_id,active=batch_id>=target['activation_batch'],
                recovered=target['semantics']<=current_after,covered=len(target['semantics']&current_after),
                total=len(target['semantics'])))

    def _trace_permission_stages(self,batch,current_after,details):
        current=details['current_before']
        truth=self.scenario._truth_sets[batch]
        stages={s:covers for (b,s),covers in self._stage_covers.items() if b==batch}
        unions={s:set().union(*covers.values()) if covers else set() for s,covers in stages.items()}
        valid=set();ranks={};reviewed=set();approved=set()
        for rank,c in enumerate(details['candidates'],1):
            cover=details['candidate_semantics'][c.candidate_id]
            if cover-current and (cover-current)<=truth:valid.update(cover)
            for q in cover:
                ranks.setdefault(q,rank)
            if c.candidate_id in details['reviewed_ids']:reviewed.update(cover)
            if c.candidate_id in details['approved_ids']:approved.update(cover)
        blocked=set(self.feedback.active(batch))
        deny_proposals=set();feedback_proposals=set()
        for covers in stages.values():
            for cover in covers.values():
                if cover & self.scenario.forbidden:deny_proposals.update(cover)
                if (cover-current) & self._feedback_before_batch:feedback_proposals.update(cover)
        for row in self.candidate_stages:
            if row['batch']!=batch:continue
            cover=stages[row['stage']][row['candidate_id']]
            row['evaluation_oracle_valid']=bool(cover-current) and (cover-current)<=truth
            row['blocked_by_known_deny']=bool(cover & self.scenario.forbidden)
            row['blocked_by_active_feedback']=bool((cover-current)&self._feedback_before_batch)
        for target in self.scenario.source_targets:
            for q in sorted(target['semantics']):
                if batch>=target['activation_batch'] and q in current_after:
                    self._permission_first_recovery.setdefault(q,batch)
                graph=self.graphs.graphs.get(q[2])
                edge=bool(graph and graph.has_edge(self.graphs.subject_node(q[0]),self.graphs.object_node(q[1])))
                self.permission_trace.append(dict(batch=batch,context=self.scenario.context_id,target_id=target['id'],
                    source_ids=target['source_ids'],permission=q,active=batch>=target['activation_batch'],
                    observed=q in self._observed,gate=q in self._gate_seen,triage=q in self._triage_seen,
                    graph=edge,generated=q in unions.get('generated',set()),
                    before_feedback=q in unions.get('before_feedback',set()),after_feedback=q in unions.get('after_feedback',set()),
                    valid_proposal=q in valid,rank=ranks.get(q),reviewed=q in reviewed,approved=q in approved,
                    known_deny=q in self.scenario.forbidden,known_counterexample=q in blocked,
                    deny_blocked_proposal=q in deny_proposals,feedback_blocked_proposal=q in feedback_proposals,
                    first_recovery_batch=self._permission_first_recovery.get(q),
                    covered_before=q in current,covered_after=q in current_after))

    def process_batch(self,batch_id):
        self._batch_id=batch_id
        metric=super().process_batch(batch_id)
        started=perf_counter()
        current=self._policy_semantics(self.current_rules)
        if current & self.scenario.forbidden or not current<=self.scenario._truth_sets[batch_id]:
            raise RuntimeError('post-update JSON reference/Deny check failed')
        self.snapshots.append(set(current))
        self.phase_timings.append(dict(batch=batch_id,phase='json_reference_verification',seconds=perf_counter()-started))
        return metric


def survival_rows(targets, per_context, batches):
    rows=[]
    for target in targets:
        activation=2;first=None
        for batch in range(activation,batches):
            if all(tuple(q[1:]) in per_context[q[0]][batch] for q in target['delta']):
                first=batch;break
        rows.append(dict(target_id=target['id'],source_ids=target['source_ids'],activation_batch=activation,
                         first_recovery_batch=first,event=first is not None,
                         duration=(first if first is not None else batches-1)-activation,
                         missing_permissions=len(target['delta'])))
    return rows


def run_json_mining(source,repairs,catalogue_path,output,*,seed=42,batches=8,requests=120,max_queries=2_000_000,profile='baseline'):
    from .json_improvements import PROFILES, pipeline_for_profile
    if profile not in PROFILES:
        raise ExtractionInputError(f'unknown JSON mining profile: {profile}')
    if batches<3 or requests<1 or max_queries<1: raise ExtractionInputError('need at least 3 batches, positive requests and verification limit')
    output=Path(output)
    if output.exists() and any(output.iterdir()): raise ExtractionInputError('output directory must be empty')
    output.mkdir(parents=True,exist_ok=True)
    implementation_files=['json_semantics.py','json_mining.py','json_survival.py','evolution.py',
        'pipeline.py','policy.py','triage.py','demand_graph.py','local_biclique.py','candidates.py',
        'review.py','compaction.py','weighting.py','metrics.py','relational.py','json_improvements.py','json_balanced.py']
    implementation={name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                    for name in implementation_files}
    started=perf_counter()
    rules,constraints,audit,manifest=audit_source(source,repairs,allow_unresolved=True)
    write_json(output/'audit.json',audit)
    unresolved=[a['id'] for a in audit if a['status']=='needs_correction']
    if unresolved:
        write_json(output/'summary.json',dict(status='blocked',stage='audit',source_ids=unresolved))
        raise ExtractionInputError(f'unresolved source rows: {unresolved}; see {output / "audit.json"}')
    catalogue=read_document(catalogue_path)
    validate_catalogue(catalogue)
    catalogue['actions']=sorted({a for r in rules for a in r['actions']})
    write_json(output/'reference_policy.json',dict(rules=rules,constraints=constraints,assumptions=manifest.get('assumptions',[])))
    write_json(output/'catalogue.json',catalogue)
    coverage,contexts,verification=materialize(rules,constraints,catalogue,max_queries)
    write_json(output/'verification.json',verification)
    if verification['issues']:
        write_json(output/'summary.json',dict(status='blocked',issues=len(verification['issues'])))
        raise ExtractionInputError(f"{len(verification['issues'])} semantic issues; see {output/'verification.json'}")
    preprocessing_seconds=perf_counter()-started
    base,targets=split_policy(coverage,seed)
    base_cover=set().union(*(g['coverage'] for g in base)) if base else set()
    write_json(output/'split.json',dict(seed=seed,base=[dict(id=g['id'],source_ids=g['source_ids']) for g in base],
         targets=[dict(id=g['id'],source_ids=g['source_ids'],activation_batch=2,delta=sorted(g['delta'])) for g in targets],
         empty_source_ids=[sid for sid,cover in coverage.items() if not cover]))
    write_json(output/'initial_policy.json',dict(permit_source_ids=[sid for g in base for sid in g['source_ids']],
                                               deny_rules=[r for r in rules if r['effect']=='Deny'],constraints=constraints))
    config=EvolutionConfig(total_batches=batches,requests_per_batch=requests,seed=seed,fixed_request_tape=True)
    snapshots={mode:{} for mode in ('unchanged','local','global_recompute')}
    reports={};totals={mode:dict(reviewed=0,approved=0,selection_seconds=0.,review_seconds=0.,batch_seconds=0.,
                               graph_local_seconds=0.,graph_global_seconds=0.,peak_bytes=0) for mode in ('local','global_recompute')}
    equivalence=[];generation_seconds=0.;candidate_screens=0;declared_denial_filters=0
    effective_configs={}
    adapter_checks=[]
    for cid,context in contexts.items():
        print(f'JSON context {cid}: {len(context["allowed"])} permitted / {len(context["denied"])} explicitly denied',flush=True)
        start=perf_counter();scenario=JsonEvolutionScenario(catalogue,cid,base_cover,targets,context,config)
        generation_seconds+=perf_counter()-start
        full_compiled=compile_permissions(context['allowed'])
        if policy_semantics(full_compiled,scenario.users,scenario.objects)!=context['allowed']:
            raise RuntimeError('JSON -> legacy ACL adapter changed decisions')
        adapter_checks.append(dict(context=cid,full_reference_equal=True,
            initial_policy_equal=policy_semantics(scenario.initial_policy(),scenario.users,scenario.objects)==scenario.base_permissions))
        if not adapter_checks[-1]['initial_policy_equal']:
            raise RuntimeError('JSON -> P0 adapter changed decisions')
        write_json(output/cid/'tape.json',scenario.tape)
        write_json(output/cid/'initial_policy.json',[serialize_rule(r) for r in scenario.initial_policy()])
        snapshots['unchanged'][cid]=[set(scenario.base_permissions) for _ in range(batches)]
        runs={}
        for mode in ('local','global_recompute'):
            pipeline=replace(pipeline_for_profile(profile,scenario.users,scenario.objects),maintenance_mode=mode)
            effective_configs[mode]=asdict(pipeline)
            experiment=JsonIncrementalExperiment(scenario,pipeline,profile=profile)
            result=experiment.run();runs[mode]=experiment
            snapshots[mode][cid]=experiment.snapshots
            totals[mode]['reviewed']+=sum(b.reviewed for b in result.batches)
            totals[mode]['approved']+=sum(b.approved for b in result.batches)
            for out,field in [('selection_seconds','selection_seconds'),('review_seconds','review_seconds'),
                              ('batch_seconds','batch_total_seconds'),('graph_local_seconds','local_seconds'),('graph_global_seconds','global_seconds')]:
                totals[mode][out]+=sum(getattr(b,field) for b in result.batches)
            totals[mode]['peak_bytes']=max(totals[mode]['peak_bytes'],max(b.local_peak_bytes for b in result.batches))
            write_json(output/cid/mode/'batches.json',[b.to_dict() for b in result.batches])
            write_json(output/cid/mode/'candidates.json',result.candidate_events)
            write_json(output/cid/mode/'holdout_trace.json',result.holdout_trace)
            write_json(output/cid/mode/'guard_screen.json',experiment.guard_screen)
            write_json(output/cid/mode/'evidence_gate.json',experiment.evidence_gate.trace if experiment.evidence_gate else [])
            write_json(output/cid/mode/'candidate_stages.json',experiment.candidate_stages)
            write_json(output/cid/mode/'permission_trace.json',experiment.permission_trace)
            write_json(output/cid/mode/'record_trace.json',experiment.record_trace)
            write_json(output/cid/mode/'phase_timings.json',experiment.phase_timings)
            if mode=='local':
                candidate_screens+=len(experiment.guard_screen)
                if experiment.evidence_gate:
                    declared_denial_filters+=sum(t['explicitly_denied'] for t in experiment.evidence_gate.trace)
            policy_document=dict(context_id=cid,environment=context['environment'],
                catalogue_sha256=digest(catalogue),domain='frozen catalogue only',
                categorical_encoding='canonical JSON scalar tokens',rules=[serialize_rule(r) for r in result.current_rules],
                reference_aliases=bool(experiment.balanced and experiment.balanced.options.grammar),
                deny_rules=[r for r in rules if r['effect']=='Deny'],constraints=constraints)
            frozen=FrozenJsonPolicy(policy_document,catalogue)
            if frozen.permissions!=experiment.snapshots[-1]:
                raise RuntimeError('policy export round trip changed decisions')
            write_json(output/cid/mode/'policy.json',policy_document)
        for batch in range(batches):
            equal=runs['local'].snapshots[batch]==runs['global_recompute'].snapshots[batch]
            equivalence.append(dict(context=cid,batch=batch,equal=equal))
            if not equal: raise RuntimeError('local/global decision mismatch')
    for mode in snapshots:
        rows=survival_rows(targets,snapshots[mode],batches)
        write_json(output/mode/'survival.json',rows)
        km=kaplan_meier(rows,batches-3)
        write_json(output/mode/'kaplan_meier.json',km)
        result=dict(targets=len(rows),recovered=sum(r['event'] for r in rows),censored=sum(not r['event'] for r in rows))
        result.update(totals.get(mode,{}))
        reviewed=result.get('reviewed',0)
        result['review_precision']=result.get('approved',0)/reviewed if reviewed else None
        missing=set().union(*(t['delta'] for t in targets)) if targets else set()
        result['target_permissions']=len(missing)
        result['recovered_target_permissions']=sum(tuple(q[1:]) in snapshots[mode][q[0]][-1] for q in missing)
        result['permission_recovery_rate']=result['recovered_target_permissions']/len(missing) if missing else None
        result['rmst']=km['rmst'];result['rmst_horizon']=km['horizon']
        reports[mode]=result
    summary=dict(status='complete',profile=profile,source_rows=len(audit),authorization_rules=len(rules),
        constraint_rows=len(constraints),contexts=len(contexts),subjects=len(catalogue['subjects']),objects=len(catalogue['objects']),
        queries_verified=verification['queries'],preprocessing_seconds=preprocessing_seconds,
        generation_seconds=generation_seconds,total_seconds=perf_counter()-started,results=reports,
        known_deny_candidates_screened=candidate_screens,known_deny_records_screened=declared_denial_filters,
        limits=['Synthetic population and requests; not real access logs.',
                'Precision is relative to the interpreted simulation policy, not independent translation accuracy.',
                'No claim of correctness outside the frozen finite catalogue; Deny discovery is out of scope.'])
    write_json(output/'equivalence.json',equivalence)
    write_json(output/'adapter_verification.json',adapter_checks)
    write_json(output/'config.json',dict(seed=seed,batches=batches,requests_per_context_batch=requests,
        implementation_sha256=implementation,
        source_sha256=digest(read_document(source)),repairs_sha256=digest(manifest),catalogue_sha256=digest(catalogue),
        profile=profile,pipeline=effective_configs))
    write_json(output/'summary.json',summary)
    write_reports(output,summary)
    return summary


def write_reports(output,summary):
    local=summary['results']['local']
    text=f'''# Kết quả flow JSON → graph/miner

Đã audit {summary['source_rows']} dòng: {summary['authorization_rules']} rule cấp quyền và {summary['constraint_rows']} ràng buộc/nghĩa vụ.
Kiểm chứng {summary['queries_verified']} quyết định trên {summary['subjects']} subject, {summary['objects']} object, {summary['contexts']} ngữ cảnh.

JSON → audit ngữ nghĩa → policy tham chiếu/P0 → quyền trên catalogue → yêu cầu mô phỏng → triage → graph → miner → EWM–AHP → oracle review → cập nhật/rút gọn.

Adapter và local/global được đối chiếu trên toàn bộ miền hữu hạn. Xem [verification](verification.json), [equivalence](equivalence.json), [audit](audit.json), [split](split.json), [cấu hình](config.json).

| Phương pháp | Target | Phục hồi | Kiểm duyệt phải | Reviewed | Precision |
|---|---:|---:|---:|---:|---:|
'''
    for name,r in summary['results'].items():
        text+=f"| {name} | {r['targets']} | {r['recovered']} | {r['censored']} | {r.get('reviewed',0)} | {r['review_precision']} |\n"
    text+=f"\nNhánh local phục hồi {local['recovered_target_permissions']}/{local['target_permissions']} quyền còn thiếu. Phục hồi một phần quyền chưa đủ để tính một target đã phục hồi hoàn toàn.\n"
    text+='\nThời gian/chi phí từng phần nằm trong [summary.json](summary.json). `peak_bytes` chỉ đo phần cập nhật graph, không phải bộ nhớ toàn tiến trình. Nhánh local vẫn tính graph toàn bộ để audit, nên tổng thời gian này không phải phép đo speedup thuần.\n'
    text+='\nDữ liệu và ngưỡng minh họa là giả lập. Kết quả không chứng nhận bản dịch đúng nghiệp vụ, không chứng minh tổng quát sang thực thể/ngữ cảnh mới. WSC của ACL nội bộ không so trực tiếp với WSC của rule nguồn.\n'
    text+='\nCơ sở phương pháp: [Xu–Stoller, Mining Attribute-based Access Control Policies](https://www3.cs.stonybrook.edu/~stoller/papers/1306.2401v4.pdf), phần 1 và 5, dùng policy/thuộc tính để sinh ACL rồi khai phá.\n'
    (output/'BAO_CAO_FLOW_JSON.md').write_text(text,encoding='utf-8')
    (output/'REVIEW_PRECISION_RECOVERY.md').write_text(f'''# Review precision và recovery trên dữ liệu JSON mô phỏng

Review precision = đề xuất được oracle duyệt / tổng đề xuất đã review. Nhánh local: {local['approved']}/{local['reviewed']} = {local['review_precision']}.
Mẫu số không gồm ứng viên được bỏ qua trước khi review; ứng viên thừa sau các cập nhật trước đó không tự được tính đúng.
Chuẩn là policy đã diễn giải và đóng băng của thí nghiệm; đây không phải đánh giá độc lập chất lượng trích xuất ngôn ngữ tự nhiên.

Target là nhóm rule có cùng tập quyền trên toàn bộ catalogue/ngữ cảnh. P0 giữ khoảng 80% nhóm; chỉ target có delta quyền chưa được P0 bao phủ mới được tính. Rule target không được đưa trực tiếp cho miner.
Tất cả target kích hoạt tại batch 2. Phục hồi xảy ra khi mọi quyền trong delta được bao phủ trên mọi ngữ cảnh có liên quan. Đơn vị đo là batch, bắt đầu từ 0 tại batch kích hoạt.

Recovery is evaluated using survival analysis, treating rules not yet recovered in the final batch as right-censored observations.

[local/survival.json](local/survival.json) lưu activation_batch, first_recovery_batch, duration, event. event=false là kiểm duyệt phải; duration bằng batch cuối trừ batch kích hoạt, không được xem là thời gian đã phục hồi. Với event=true, duration là batch phục hồi đầu tiên trừ batch kích hoạt.
Hiện phục hồi {local['recovered']}/{local['targets']} target, {local['censored']} target kiểm duyệt phải. Không tính trung bình chỉ trên các target phục hồi để đại diện toàn bộ mẫu.
Đã tính [Kaplan–Meier](local/kaplan_meier.json): S(t) là tỷ lệ ước lượng chưa phục hồi; 1−S(t) là xác suất phục hồi tích lũy. Các trường hợp event và censor cùng thời điểm dùng cùng risk set trước khi loại censor. RMST tại H={local['rmst_horizon']} batch là {local['rmst']}; đó là thời gian chờ phục hồi bị giới hạn bởi H, không phải thời gian phục hồi trung bình không giới hạn. Không ước lượng khoảng tin cậy hay tuyên bố ý nghĩa thống kê từ một seed.

Nguồn phương pháp: [NIST về right censoring](https://itl.nist.gov/div898/handbook/apr/section1/apr131.htm), [NIST về Kaplan–Meier](https://www.itl.nist.gov/div898/handbook/apr/section2/apr215.htm).

So sánh với [unchanged](unchanged/survival.json) và [global_recompute](global_recompute/survival.json) dùng cùng catalogue, target và chuỗi yêu cầu. Catalogue được dựng từ cả bộ nguồn nên đây là thử nghiệm khôi phục trên miền giả lập đã biết, không phải kiểm chứng tổng quát độc lập.
''',encoding='utf-8')
