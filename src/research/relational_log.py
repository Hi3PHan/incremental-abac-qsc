"""Observed-log relational rule learning: A (CART) and B (beam covering).

Both learners use exactly the same public-graph feature dictionary and labelled
log rows. There is no complete-ACL, oracle, query, or reference-policy argument.
Unlogged requests have no training label. This is a project implementation.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .dtrm_features import generate_partition_features, feature_cost
from .dtrm_rules import canonical_rule
from .dtrm_tree import BooleanCART, UnexpressibleLabels
from .evaluate import Evaluator, condition, encode, positions, predicate
from .io import rule_json, rule_from_json
from .log_adapter import catalogue_document, catalogue_from_document, scoped_observations
from .model import Atom, Label
from .reporting import oral_catalogue_text, oral_rules_text, oral_native_catalogue


def negate(atom):
    op=atom.op[4:] if atom.op.startswith('not_') else 'not_'+atom.op
    return Atom(atom.side,atom.path,op,atom.value,atom.other_path)


class RowEvaluator:
    """Evaluate only supplied requests, with the existing ORAL2 semantics."""
    def __init__(self,catalogue):
        self.catalogue=catalogue;self.values={}

    def resolve(self,side,identity,path):
        key=(side,identity,path)
        if key not in self.values:self.values[key]=self.catalogue.resolve(side,identity,path)
        return self.values[key]

    def atom(self,permission,atom):
        subject,resource,_=permission;c=self.catalogue
        if atom.side=='constraint':
            left=self.resolve('subject',subject,atom.path)
            right=self.resolve('resource',resource,atom.other_path)
            if left is None or right is None or left==frozenset() or right==frozenset():
                return atom.op.startswith('not_')
            return predicate(atom.op,left,right)
        identity=subject if atom.side=='subject' else resource
        return condition(atom,self.resolve(atom.side,identity,atom.path),c)

    def rule(self,permission,rule):
        return permission[2] in rule.actions and all(self.atom(permission,a) for a in rule.atoms)

    def policy(self,permission,rules):
        return any(self.rule(permission,r) for r in rules)


@dataclass
class TrainingPartition:
    key: tuple
    observations: tuple
    features: tuple
    matrix: np.ndarray
    labels: np.ndarray
    dictionary_sha256: str
    matrix_sha256: str
    generated_features: int
    constant_features: int
    equivalent_columns: int
    raw_features: tuple = ()
    raw_matrix: np.ndarray | None = None


def type_guards(catalogue,subject_type,resource_type):
    atoms=[]
    for side,kind,entities in [('subject',subject_type,catalogue.users),
                               ('resource',resource_type,catalogue.resources)]:
        atoms.append(Atom(side,'__type__','isa',(kind,)))
        # A parent-class ORAL declaration also matches descendants. Use public
        # exact-type IDs only for this schema guard, never as label memorization.
        if any(n['__type__']!=kind and kind in catalogue.ancestors(n['__type__']) for n in entities.values()):
            atoms.append(Atom(side,'id','in',tuple(i for i,n in sorted(entities.items()) if n['__type__']==kind)))
    return atoms


def local_primitive(atom,catalogue,st,rt):
    if atom.side=='constraint' or '.' in atom.path:return False
    kind=st if atom.side=='subject' else rt
    spec=catalogue.fields(kind).get(atom.path)
    return spec is not None and spec[0] not in catalogue.schema


class PublicFeatureCache:
    """Label-free row values for one fixed public graph; scoped to a timeline."""
    def __init__(self):
        self.signature=None;self.features={};self.rows={};self.catalogue=None

    def columns(self,catalogue,key,observations,feature_mode,path_limit,constraint_limit,max_features):
        if self.catalogue is not catalogue:
            signature=hashlib.sha256(json.dumps(catalogue_document(catalogue),sort_keys=True).encode()).hexdigest()
            if self.signature is not None and self.signature!=signature:raise ValueError('feature cache graph changed')
            self.signature=signature;self.catalogue=catalogue
        cache_key=(key[:2],feature_mode,path_limit,constraint_limit,max_features)
        if cache_key not in self.features:
            self.features[cache_key]=partition_features(catalogue,key,feature_mode,path_limit,constraint_limit,max_features)
            self.rows[cache_key]={}
        features=self.features[cache_key];rows=self.rows[cache_key];row_evaluator=RowEvaluator(catalogue)
        for observation in observations:
            request=observation.permission[:2]
            if request not in rows:
                rows[request]=np.fromiter((row_evaluator.atom(observation.permission,a) for a in features),dtype=np.uint8,count=len(features))
        matrix=np.vstack([rows[o.permission[:2]] for o in observations]) if features else np.empty((len(observations),0),dtype=np.uint8)
        return features,[matrix[:,j] for j in range(len(features))]


def partition_features(catalogue,key,feature_mode,path_limit,constraint_limit,max_features):
    st,rt,_=key
    features=generate_partition_features(Evaluator(catalogue),st,rt,path_limit=path_limit,
                                         constraint_limit=constraint_limit,max_features=max_features)
    if feature_mode=='relational':features=[a for a in features if a.side=='constraint']
    elif feature_mode=='unary':features=[a for a in features if local_primitive(a,catalogue,st,rt)]
    elif feature_mode=='unary_paths':features=[a for a in features if a.side!='constraint']
    return features


def build_partition(catalogue,key,observations,*,feature_mode,path_limit,constraint_limit,max_features,feature_cache=None):
    st,rt,_=key;row_evaluator=RowEvaluator(catalogue)
    if feature_cache is None:
        features=partition_features(catalogue,key,feature_mode,path_limit,constraint_limit,max_features)
        columns=None
    else:
        features,columns=feature_cache.columns(catalogue,key,observations,feature_mode,path_limit,constraint_limit,max_features)
    representatives={};constants=0;equivalent=0;raw_columns=[]
    for index,atom in enumerate(features):
        column=(np.fromiter((row_evaluator.atom(o.permission,atom) for o in observations),dtype=np.uint8)
                if columns is None else columns[index])
        raw_columns.append(column)
        if np.all(column==column[0]):constants+=1;continue
        packed=np.packbits(column,bitorder='little').tobytes()
        previous=representatives.get(packed)
        if previous is not None:
            equivalent+=1
            if (feature_cost(atom,'ORAL2'),atom.key)>=(feature_cost(previous[0],'ORAL2'),previous[0].key):continue
        representatives[packed]=(atom,column)
    selected=sorted(representatives.values(),key=lambda pair:pair[0].key)
    atoms=tuple(a for a,_ in selected)
    matrix=np.column_stack([col for _,col in selected]) if selected else np.empty((len(observations),0),dtype=np.uint8)
    labels=np.array([o.confirmed_label==Label.PERMIT for o in observations],dtype=np.uint8)
    dictionary=hashlib.sha256(repr(tuple(a.key for a in atoms)).encode()).hexdigest()
    matrix_hash=hashlib.sha256(matrix.tobytes()+repr(matrix.shape).encode()).hexdigest()
    return TrainingPartition(key,tuple(observations),atoms,matrix,labels,dictionary,matrix_hash,
                             len(features),constants,equivalent,tuple(features),
                             np.column_stack(raw_columns) if raw_columns else np.empty((len(observations),0),dtype=np.uint8))


class RelationalLogLearner:
    implementation='observed_rows_relational_ab_v1'

    def __init__(self,*,method='A',feature_mode='all',path_limit=3,constraint_limit=6,
                 max_features=20000,beam_width=24,max_atoms=8,max_expansions=200000,
                 guard_selection='off',simplify_policy=False,simplification_budget=10000,feature_cache=None):
        if method not in {'A','B'}:raise ValueError('method must be A or B')
        if feature_mode not in {'all','relational','unary','unary_paths'}:raise ValueError('invalid feature mode')
        if guard_selection not in {'off','alias_current','supplemental'}:raise ValueError('invalid guard selection')
        if type(simplify_policy) is not bool:raise ValueError('simplify_policy must be boolean')
        if type(simplification_budget) is not int or not 1<=simplification_budget<=10000:
            raise ValueError('simplification budget must be between 1 and 10000')
        if any(type(v) is not int or v<1 for v in [path_limit,constraint_limit,max_features,beam_width,max_atoms,max_expansions]):
            raise ValueError('bounds must be positive integers')
        self.method=method;self.feature_mode=feature_mode
        self.feature_cache=feature_cache
        self.config=dict(path_limit=path_limit,constraint_limit=constraint_limit,max_features=max_features,
                         beam_width=beam_width,max_atoms=max_atoms,max_expansions=max_expansions,
                         guard_selection=guard_selection,simplify_policy=simplify_policy,
                         simplification_budget=simplification_budget)
        self.rules=();self.candidates=();self.partitions=[];self.artifacts=[];self.report={};self.catalogue=None

    def _tree(self,part,guards):
        tree=BooleanCART()
        tree.fit(part.matrix,part.labels,feature_names=[repr(a.key) for a in part.features],
                 feature_wsc=[feature_cost(a,'ORAL2') for a in part.features])
        rules=[]
        for path in tree.permit_paths():
            atoms=[part.features[i] if value else negate(part.features[i]) for i,value in path]
            rules.append(canonical_rule([*guards,*atoms],{part.key[2]},'ORAL2'))
        if not np.array_equal(tree.predict(part.matrix),part.labels):raise ValueError('tree changed training decisions')
        return rules,dict(tree=tree.artifact(),search_expansions=0,status='completed')

    def _cover(self,part,guards):
        size=len(part.labels);domain=(1<<size)-1
        positive=encode(part.labels);negative=domain&~positive;remaining=positive
        literals=[]
        for index,atom in enumerate(part.features):
            bits=encode(part.matrix[:,index])
            literals.extend([(atom,bits),(negate(atom),domain&~bits)])
        literals.sort(key=lambda pair:pair[0].key)
        rules=[];expansions=0;exhausted=False;trace=[]
        while remaining:
            seed=next(positions(remaining));eligible=[v for v in literals if v[1]&(1<<seed)]
            beam=[((),domain,-1)];best=None;seen={};states=0
            for depth in range(self.config['max_atoms']+1):
                following=[]
                for atoms,bits,last in beam:
                    p=(bits&positive).bit_count();n=(bits&negative).bit_count()
                    rule=canonical_rule([*guards,*atoms],{part.key[2]},'ORAL2')
                    if p and not n:
                        score=((bits&remaining).bit_count()/max(1,rule.wsc),-rule.wsc,-len(atoms))
                        if best is None or score>best[0]:best=(score,rule,bits)
                        continue
                    if depth==self.config['max_atoms']:continue
                    for i in range(last+1,len(eligible)):
                        atom,mask=eligible[i];new=bits&mask
                        if new==bits:continue
                        if expansions>=self.config['max_expansions']:exhausted=True;break
                        expansions+=1;new_atoms=atoms+(atom,)
                        cost=canonical_rule([*guards,*new_atoms],{part.key[2]},'ORAL2').wsc
                        state=(new,i)
                        if seen.get(state,float('inf'))<=cost:continue
                        seen[state]=cost;states+=1
                        pp=(new&positive).bit_count();nn=(new&negative).bit_count()
                        rank=(nn/max(1,pp+nn),-((new&remaining).bit_count()/max(1,cost)),cost,
                              tuple(a.key for a in new_atoms))
                        following.append((rank,new_atoms,new,i))
                    if exhausted:break
                if exhausted or not following:break
                beam=[(atoms,bits,last) for _,atoms,bits,last in sorted(following)[:self.config['beam_width']]]
            if best is None or exhausted:break
            rules.append(best[1]);trace.append(dict(seed=seed,support=(best[2]&positive).bit_count(),
                                                   new_support=(best[2]&remaining).bit_count(),states=states))
            remaining &= ~best[2]
        status='search_budget_exhausted' if exhausted else ('unexpressible_or_depth_limited' if remaining else 'completed')
        return rules,dict(search_expansions=expansions,status=status,cover_trace=trace,
                          uncovered_positive_rows=remaining.bit_count())

    def fit(self,catalogue,events,*,as_of=0,valid_from=0,policy_epoch='0'):
        started=perf_counter();catalogue=catalogue_from_document(catalogue_document(catalogue))
        observations,scope=scoped_observations(events,catalogue,as_of=as_of,valid_from=valid_from,policy_epoch=policy_epoch)
        # The only labels admitted to training are explicit confirmed log labels.
        labelled=tuple(o for o in observations if o.confirmed_label!=Label.UNKNOWN)
        groups=defaultdict(list)
        for o in labelled:
            s,r,a=o.permission
            groups[(catalogue.users[s]['__type__'],catalogue.resources[r]['__type__'],a)].append(o)
        self.catalogue=catalogue;self.observations=labelled;self.partitions=[];self.artifacts=[]
        candidates=[];reports=[];feature_seconds=learning_seconds=0;self.transformation_trace=[]
        refinement_evaluator=Evaluator(catalogue) if self.config['guard_selection']!='off' else None
        for key,rows in sorted(groups.items()):
            fstart=perf_counter()
            part=build_partition(catalogue,key,rows,feature_mode=self.feature_mode,
                path_limit=self.config['path_limit'],constraint_limit=self.config['constraint_limit'],max_features=self.config['max_features'],
                feature_cache=self.feature_cache)
            feature_seconds+=perf_counter()-fstart;self.partitions.append(part)
            guards=type_guards(catalogue,key[0],key[1]);lstart=perf_counter()
            try:
                rules,artifact=self._tree(part,guards) if self.method=='A' else self._cover(part,guards)
            except UnexpressibleLabels as exc:
                rules=[];artifact=dict(status='unexpressible',error=str(exc),search_expansions=0)
            if refinement_evaluator is not None:
                from .relational_refinement import select_guards
                relevant=[o for o in observations if (catalogue.users[o.permission[0]]['__type__'],
                    catalogue.resources[o.permission[1]]['__type__'],o.permission[2])==key]
                rules,trace=select_guards(part,rules,relevant,refinement_evaluator,self.config['guard_selection'])
                self.transformation_trace.extend(trace)
            learning_seconds+=perf_counter()-lstart
            artifact.update(partition=key,dictionary_sha256=part.dictionary_sha256,matrix_sha256=part.matrix_sha256)
            self.artifacts.append(artifact);candidates.extend(rules)
            p=int(part.labels.sum());n=len(rows)-p
            reports.append(dict(partition=key,rows=len(rows),permits=p,denies=n,
                single_class=not(p and n),features=len(part.features),generated_features=part.generated_features,
                constant_features=part.constant_features,equivalent_columns=part.equivalent_columns,
                dictionary_sha256=part.dictionary_sha256,matrix_sha256=part.matrix_sha256,
                status=artifact['status'],search_expansions=artifact['search_expansions'],candidates=len(rules)))
        self.candidates=tuple(sorted({r.key:r for r in candidates}.values(),key=lambda r:r.key))
        merged={}
        for rule in self.candidates:merged.setdefault(rule.atoms,set()).update(rule.actions)
        self.rules=tuple(sorted((canonical_rule(atoms,actions,'ORAL2') for atoms,actions in merged.items()),key=lambda r:r.key))
        self.simplification_report=dict(status='disabled',checks=0)
        if self.config['simplify_policy']:
            from .relational_refinement import simplify_verified
            self.rules,self.simplification_report,trace=simplify_verified(self.rules,catalogue,
                budget=self.config['simplification_budget'])
            self.transformation_trace.extend(trace)
        row_e=RowEvaluator(catalogue);train=classification_metrics(row_e,self.rules,labelled)
        if train['fp']:raise ValueError('learned candidate contradicts a labelled training DENY')
        self.report=dict(implementation=self.implementation,method=self.method,feature_mode=self.feature_mode,
            status='insufficient_evidence' if not labelled else ('incomplete' if train['fn'] else 'completed'),
            supervision='confirmed_log_rows_only',complete_acl_used=False,reference_policy_used=False,
            unlogged_labels_created=0,query_calls=0,config=self.config,scope=scope,partitions=reports,
            training=train,training_requests=len(labelled),rules=len(self.rules),candidates=len(self.candidates),
            wsc=sum(r.wsc for r in self.rules),relational_rules=sum(any(a.side=='constraint' for a in r.atoms) for r in self.rules),
            identity_rules=sum(r.uses_identity for r in self.rules),
            learned_root_identity_rules=sum(any(a.op!='isa' and a.side!='constraint' and a.path=='id'
                and a not in type_guards(catalogue,
                    next(a.value[0] for a in r.atoms if a.side=='subject' and a.op=='isa'),
                    next(a.value[0] for a in r.atoms if a.side=='resource' and a.op=='isa')) for a in r.atoms) for r in self.rules),
            negated_literals=sum(a.op.startswith('not_') for r in self.rules for a in r.atoms),
            feature_seconds=feature_seconds,learning_seconds=learning_seconds,total_seconds=perf_counter()-started,
            graph_version=catalogue.graph_version,policy_epoch=policy_epoch,as_of=as_of,valid_from=valid_from,
            graph_visibility='public complete graph; graph-heldout entities not evaluated here',
            candidate_status='pending_review',single_class_behavior='constant leaf fitted from observed rows; not a full-domain guarantee')
        guard_wsc=0
        for rule in self.rules:
            st=next(a.value[0] for a in rule.atoms if a.side=='subject' and a.op=='isa')
            rt=next(a.value[0] for a in rule.atoms if a.side=='resource' and a.op=='isa')
            guards=type_guards(catalogue,st,rt)
            guard_wsc+=sum(feature_cost(a,'ORAL2') for a in rule.atoms if a in guards)
        self.report.update(wsc_version='ORAL2_signed_unit_weights_v1',wsc_guard=guard_wsc,
            wsc_without_guard=self.report['wsc']-guard_wsc,
            literals=sum(a.op!='isa' for r in self.rules for a in r.atoms),
            postprocess_train_check_seconds=max(0.,self.report['total_seconds']-feature_seconds-learning_seconds))
        self.report['total_seconds']=perf_counter()-started
        self.report['postprocess_train_check_seconds']=max(0.,self.report['total_seconds']-feature_seconds-learning_seconds)
        from .relational_refinement import coverage_report,policy_complexity
        self.report.update(policy_complexity(self.rules,catalogue))
        self.report.update(transformation_trace=self.transformation_trace,simplification=self.simplification_report,
            coverage_report=coverage_report(catalogue,labelled))
        return self.rules

    def export(self,folder,*,partition_artifacts=True):
        if self.catalogue is None:raise ValueError('fit before export')
        started=perf_counter()
        folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
        write=lambda name,data:(folder/name).write_text(json.dumps(data,indent=2)+'\n')
        write('policy.json',dict(format='observed-log-rebac-v1',default_decision='DENY',effect='PERMIT',
                                graph_version=self.catalogue.graph_version,rules=[rule_json(r) for r in self.rules]))
        (folder/'objects.oral').write_text(oral_catalogue_text(self.catalogue))
        (folder/'policy.oral').write_text(oral_rules_text(self.rules))
        combined=folder/'combined.oral'
        combined.write_text((folder/'objects.oral').read_text()+(folder/'policy.oral').read_text())
        candidate_rows=[];row_e=RowEvaluator(self.catalogue)
        for rule in self.candidates:
            support=[o.permission for o in self.observations if row_e.rule(o.permission,rule) and o.confirmed_label==Label.PERMIT]
            contradictions=[o.permission for o in self.observations if row_e.rule(o.permission,rule) and o.confirmed_label==Label.DENY]
            candidate_rows.append(dict(rule_json(rule),source='relational_log',method=self.method,status='pending_review',
                graph_version=self.catalogue.graph_version,policy_epoch=self.report['policy_epoch'],
                support=len(support),contradictions=len(contradictions),supporting_requests=support,
                unconstrained_type_action_grant=all(a.op=='isa' or (a.side!='constraint' and a.path=='id') for a in rule.atoms),
                features_source='public graph',labels_source='training log only'))
        write('candidates.json',candidate_rows)
        write('transformation_trace.json',self.transformation_trace)
        write('coverage_report.json',self.report['coverage_report'])
        for index,(part,artifact) in enumerate(zip(self.partitions,self.artifacts) if partition_artifacts else ()):
            sub=folder/f'partition_{index:03d}';sub.mkdir(exist_ok=True)
            np.savez_compressed(sub/'matrix.npz',X=part.matrix,y=part.labels)
            np.savez_compressed(sub/'pre_filter_matrix.npz',X=part.raw_matrix)
            from .relational_refinement import feature_metadata
            write(f'partition_{index:03d}/pre_filter_metadata.json',feature_metadata(part))
            (sub/'features.json').write_text(json.dumps([dict(side=a.side,path=a.path,op=a.op,
                 value=rule_json(canonical_rule([a],[],'ORAL2'))['atoms'][0]['value'],other_path=a.other_path) for a in part.features],indent=2)+'\n')
            (sub/'rows.json').write_text(json.dumps([dict(permission=o.permission,label=o.confirmed_label.value) for o in part.observations],indent=2)+'\n')
            (sub/'learner.json').write_text(json.dumps(artifact,indent=2)+'\n')
        # Validate only our own export, never a source/reference policy.
        verify_started=perf_counter()
        restored=tuple(rule_from_json(r) for r in json.loads((folder/'policy.json').read_text())['rules'])
        e=Evaluator(self.catalogue)
        if e.policy(restored)!=e.policy(self.rules):raise ValueError('JSON export changed semantics')
        if self.rules:
            from .parser import parse
            decoded=parse(combined)
            native_graph=oral_native_catalogue(self.catalogue)
            if (decoded.catalogue.nodes!=native_graph.nodes or e.policy(decoded.reference_rules)!=e.policy(self.rules)
                    or Evaluator(native_graph).policy(decoded.reference_rules)!=e.policy(self.rules)):
                raise ValueError('ORAL export changed semantics')
        self.report['export_validation']='own_json_and_oral_roundtrip_matched'
        self.report['partition_artifacts']=partition_artifacts
        self.report['export_seconds']=verify_started-started
        self.report['export_verify_seconds']=perf_counter()-verify_started
        write('report.json',self.report)


def classification_metrics(row_evaluator,rules,observations):
    tp=fp=fn=tn=0
    for o in observations:
        if o.confirmed_label==Label.UNKNOWN:continue
        predicted=row_evaluator.policy(o.permission,rules);positive=o.confirmed_label==Label.PERMIT
        tp+=int(predicted and positive);fp+=int(predicted and not positive)
        fn+=int(not predicted and positive);tn+=int(not predicted and not positive)
    precision=tp/(tp+fp) if tp+fp else None
    recall=tp/(tp+fn) if tp+fn else None
    return dict(tp=tp,fp=fp,fn=fn,tn=tn,precision=precision,recall=recall,
                recovery_log=recall,fpr=fp/(fp+tn) if fp+tn else None,
                permits=tp+fn,denies=fp+tn,
                jaccard=tp/(tp+fp+fn) if tp+fp+fn else None,
                f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
                specificity=tn/(tn+fp) if tn+fp else None,
                balanced_accuracy=(recall+tn/(tn+fp))/2 if tn+fp and tp+fn else None,
                labelled_requests=tp+fp+fn+tn)
