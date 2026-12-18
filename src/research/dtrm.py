"""Reference-isolated DTRM integration with incremental feature/partition caches.

The native split audit is separate. This backend transparently identifies its
Python feature and postprocessing variants until all fidelity gates pass.
"""
from __future__ import annotations
from collections import defaultdict
import hashlib
import numpy as np
from time import perf_counter

from .dtrm_features import (generate_partition_features,feature_cost,
                            catalogue_signature)
from .dtrm_features import potential_dependencies
from .dtrm_rules import RuleProcessor,canonical_rule,simplify_inherited_policy
from .dtrm_tree import BooleanCART,UnexpressibleLabels
from .evaluate import Evaluator,positions
from .miners import BottomUpMiner,EvidenceStore
from .model import Atom,Rule
from .io import json_value


def binary_vector(bits,size):
    return np.unpackbits(np.frombuffer(bits.to_bytes((size+7)//8,'little'),dtype=np.uint8),
                         bitorder='little')[:size]


def binary_matrix(columns,rows,size):
    # Unpack each column once. Per-cell arbitrary-size integer masking copied
    # thousands of bytes for each cell on the large ABAC request domains.
    matrix=np.empty((len(rows),len(columns)),dtype=np.uint8)
    for index,bits in enumerate(columns):matrix[:,index]=binary_vector(bits,size)[rows]
    return matrix


class DTRMMiner(BottomUpMiner):
    implementation='dtrm_python_integration_variant_v2'

    def __init__(self,catalogue,*,complete_acl=False,path_limit=3,constraint_limit=6,
                 criterion='gini',tie_tolerance=1e-12,max_features=20000,search_budget=200000,
                 constraint_extra_distance=0):
        super().__init__(catalogue,complete_acl=complete_acl,path_limit=path_limit,
                         constraint_limit=constraint_limit,max_features=max_features)
        # Validate the requested criterion before any data is consumed.
        BooleanCART(criterion=criterion,tie_tolerance=tie_tolerance)
        self.criterion=criterion;self.tie_tolerance=tie_tolerance
        self.search_budget=search_budget;self.constraint_extra_distance=constraint_extra_distance
        self.partition_cache={};self.feature_partitions={};self.partition_dependencies={};self.artifacts={}
        self.reviewed_rules=None
        self._shape=catalogue_signature(catalogue);self._changed_fields=None
        self._graph_version=catalogue.graph_version
        self._rebuild_reason='initial_fit'

    @property
    def variant(self):
        if not self.complete_acl:return 'dtrm_log_extension'
        return 'dtrm_oral' if self.evaluator.catalogue.language=='ORAL2' else 'dtrm_abac_extension'

    def fit(self,observations,now=0):
        self.store=EvidenceStore(self.store.review_ttl);self.store.update(observations,now)
        self.partition_cache={};self.feature_partitions={};self.partition_dependencies={};self._changed_fields=None
        self._rebuild_reason='initial_fit'
        return self._mine()

    def update(self,observations,catalogue=None,now=0,changed_fields=()):
        start=perf_counter();self._changed_fields=set();self._rebuild_reason=None
        if catalogue is not None:
            shape=catalogue_signature(catalogue)
            if shape!=self._shape:
                self.partition_cache={};self.feature_partitions={};self.partition_dependencies={};self._changed_fields=None
                self._rebuild_reason='domain_or_schema_changed';self._shape=shape
            elif catalogue.graph_version!=self._graph_version or changed_fields:
                self._changed_fields=set(changed_fields) if changed_fields else None
                if not changed_fields:self._rebuild_reason='graph_update_without_dependency_delta'
            self.evaluator.invalidate(catalogue,changed_fields)
            self._graph_version=catalogue.graph_version
        self.store.update(observations,now);index_seconds=perf_counter()-start
        result=self._mine();self.stats['index_update_seconds']=index_seconds
        return result

    def _partitions(self):
        c=self.evaluator.catalogue;e=self.evaluator
        if c.language=='ABAC':return {('','',a):e.pair_all for a in e.actions}
        subject=defaultdict(list);resource=defaultdict(list)
        for i,identity in enumerate(e.users):subject[c.users[identity]['__type__']].append(i)
        for i,identity in enumerate(e.resources):resource[c.resources[identity]['__type__']].append(i)
        parts={}
        for st,us in sorted(subject.items()):
            for rt,rs in sorted(resource.items()):
                bits=0
                for u in us:
                    for r in rs:bits |= 1<<(u*len(e.resources)+r)
                for action in e.actions:parts[(st,rt,action)]=bits
        return parts

    def _type_atoms(self,st,rt):
        if self.evaluator.catalogue.language=='ABAC':return []
        c=self.evaluator.catalogue
        atoms=[Atom('subject','__type__','isa',(st,)),Atom('resource','__type__','isa',(rt,))]
        # Native inherited class declarations include descendants. Restrict an
        # exact root-class partition using public root IDs, rather than inventing
        # an undeclared '__type__' condition that cannot be exported to ORAL.
        # This extension's encoding cost remains visible in WSC and ID counts.
        for side,kind,entities in [('subject',st,c.users),('resource',rt,c.resources)]:
            if any(v['__type__']!=kind and kind in c.ancestors(v['__type__']) for v in entities.values()):
                identities=tuple(k for k,v in sorted(entities.items()) if v['__type__']==kind)
                atoms.append(Atom(side,'id','in',identities))
        return atoms

    def _generate_features(self, e, st, rt, domain=None):
        return generate_partition_features(e,st,rt,path_limit=self.path_limit,
            constraint_limit=self.constraint_limit,max_features=self.max_features,
            constraint_extra_distance=self.constraint_extra_distance)

    def _feature_dependencies(self, c, st, rt):
        return potential_dependencies(c,st,rt,self.path_limit,self.constraint_limit)

    def _rule_language(self):
        return self.evaluator.catalogue.language

    def _mine(self):
        start=perf_counter();e=self.evaluator;c=e.catalogue
        positive,negative=self.store.bits(e,self.complete_acl)
        prior=self.reviewed_rules if self.reviewed_rules is not None else self.rules
        if not self.complete_acl and (not positive or not negative):
            self.rules=tuple(prior)
            self.stats=dict(implementation=self.implementation,variant=self.variant,status='insufficient_supervision',
                mining_seconds=0.,feature_seconds=0.,tree_fit_seconds=0.,
                positive_labels=positive.bit_count(),negative_labels=negative.bit_count(),
                supervision='confirmed_only',retained_prior_policy=True,partition_rebuilds=0)
            return self.rules
        feature_seconds=tree_seconds=extraction_seconds=negation_seconds=simplify_seconds=0.
        rebuilt=cache_hits=updated_columns=feature_count=node_count=0
        matrix_seconds=0.;constant_denied=0
        new_cache={};all_rules=[];untrained=[];artifacts={};built_pairs=set()
        for key,domain in self._partitions().items():
            st,rt,action=key
            pp=e.project_action(positive,action)&domain;nn=e.project_action(negative,action)&domain
            active=pp|nn;old=self.partition_cache.get(key)
            if self.complete_acl and not pp:
                # The paper learns only type/action partitions with permits.
                # This partition is a known constant DENY; no feature matrix
                # is needed, but its evidence and leaf stay in the artifacts.
                if not domain:continue
                byte_count=(e.pair_n+7)//8
                signature=hashlib.sha256(b'constant_deny'+domain.to_bytes(byte_count,'little')).hexdigest()
                if old and old['signature']==signature:cache_hits+=1
                else:rebuilt+=1
                constant_denied+=1;node_count+=1
                artifact=dict(implementation='dtrm_constant_deny_acl_partition',criterion=self.criterion,
                    tie_breaker='feature_wsc_then_canonical_key',tie_tolerance=self.tie_tolerance,
                    feature_names=[],feature_wsc=[],feature_atoms=[],partition=key,graph_version=c.graph_version,
                    nodes=[dict(feature=-1,left=-1,right=-1,label=0,samples=domain.bit_count(),positives=0,
                                impurity=0.,split_impurity=None,depth=0)],max_depth=0,
                    training_rows_encoding='pair_bitset_hex',training_rows_bitset=hex(domain),
                    training_labels_encoding='constant',training_label=0,
                    reason='complete_acl_confirms_no_permits_in_partition')
                artifacts[repr(key)]=artifact
                new_cache[key]=dict(signature=signature,features=(),coverage=(),rules=(),artifact=artifact)
                continue
            if not self.complete_acl and (not pp or not nn):
                untrained.append(key)
                # A one-class partial partition is not sufficient to create a
                # universal rule. Preserve its previous reviewed/initial rules.
                all_rules.extend(r for r in prior if action in r.actions and e.rule_pairs(r)&domain)
                if old:new_cache[key]=old
                continue
            fstart=perf_counter();pair_key=(st,rt)
            features=self.feature_partitions.get(pair_key)
            affected=pair_key not in built_pairs and (features is None or self._changed_fields is None or
                      bool(self.partition_dependencies.get(pair_key,frozenset())&self._changed_fields))
            if affected:
                features=self._generate_features(e,st,rt,domain)
                self.feature_partitions[pair_key]=features
                self.partition_dependencies[pair_key]=self._feature_dependencies(c,st,rt)
            built_pairs.add(pair_key)
            coverage=[e.atom_pairs(a)&domain for a in features]
            if old:
                previous={a.key:b for a,b in zip(old['features'],old['coverage'])}
                updated_columns+=sum(previous.get(a.key)!=b for a,b in zip(features,coverage))
            else:updated_columns+=len(features)
            # Binary bitsets avoid Python's decimal-integer conversion limit on
            # large request universes and bound the hashing representation.
            signature_hash=hashlib.sha256();byte_count=(e.pair_n+7)//8
            for bits in (pp,nn):signature_hash.update(bits.to_bytes(byte_count,'little'))
            for atom,bits in zip(features,coverage):
                signature_hash.update(repr(atom.key).encode());signature_hash.update(b'\0')
                signature_hash.update(bits.to_bytes(byte_count,'little'))
            signature=signature_hash.hexdigest()
            feature_seconds+=perf_counter()-fstart;feature_count+=len(features)
            if old and old['signature']==signature:
                cache_hits+=1;new_cache[key]=old;all_rules.extend(old['rules'])
                if old.get('artifact'):
                    artifacts[repr(key)]=dict(old['artifact'],graph_version=c.graph_version)
                    node_count+=len(old['artifact']['nodes'])
                continue
            mstart=perf_counter();rows=np.flatnonzero(binary_vector(active,e.pair_n))
            y=binary_vector(pp,e.pair_n)[rows]
            # Deduplicate coverage within the current snapshot, preferring WSC
            # then canonical key; graph updates reconsider every such group.
            representatives={}
            for atom,bits in zip(features,coverage):
                if bits&active in {0,active}:continue
                masked=bits&active;previous=representatives.get(masked)
                if previous is None or (feature_cost(atom,c.language),atom.key)<(feature_cost(previous,c.language),previous.key):
                    representatives[masked]=atom
            selected=sorted(representatives.values(),key=lambda a:a.key)
            selected_bits=[e.atom_pairs(a)&domain for a in selected]
            x=binary_matrix(selected_bits,rows,e.pair_n)
            matrix_seconds+=perf_counter()-mstart
            tstart=perf_counter();tree=BooleanCART(criterion=self.criterion,tie_tolerance=self.tie_tolerance)
            try:
                tree.fit(x,y,feature_names=[repr(a.key) for a in selected],
                         feature_wsc=[feature_cost(a,c.language) for a in selected])
            except UnexpressibleLabels:
                if c.language!='ABAC':raise
                # Explicit ABAC identity fallback is an extension, kept visible
                # in rules and feature artifacts; ORAL audit never uses it.
                for side,path,entities in [('subject','uid',c.users),('resource','rid',c.resources)]:
                    selected.extend(Atom(side,path,'in',(identity,)) for identity in sorted(entities))
                fallback_start=perf_counter()
                x=binary_matrix([e.atom_pairs(a)&domain for a in selected],rows,e.pair_n)
                fallback_seconds=perf_counter()-fallback_start
                matrix_seconds+=fallback_seconds;tstart+=fallback_seconds
                tree.fit(x,y,feature_names=[repr(a.key) for a in selected],feature_wsc=[feature_cost(a,c.language) for a in selected])
            if not np.array_equal(tree.predict(x),y):raise ValueError('tree training label disagreement')
            tree_seconds+=perf_counter()-tstart;rebuilt+=1;node_count+=len(tree.nodes)
            rstart=perf_counter();rules=[];types=self._type_atoms(st,rt)
            for path in tree.permit_paths():
                atoms=list(types)
                for feature,value in path:
                    a=selected[feature]
                    atoms.append(a if value else Atom(a.side,a.path,'not_'+a.op,a.value,a.other_path))
                rules.append(canonical_rule(atoms,{action},self._rule_language()))
            extraction_seconds+=perf_counter()-rstart
            partition_positive=e.expand_pairs(pp)&e.action_bits({action})
            partition_negative=e.expand_pairs(nn)&e.action_bits({action})
            # Outside this exact root partition is disallowed during processing.
            partition_negative |= e.action_bits({action}) & ~e.expand_pairs(domain)
            processor=RuleProcessor(e,partition_positive,partition_negative,search_budget=self.search_budget)
            rules=processor.eliminate_negatives(rules,selected)
            rules=processor.optimize(rules)
            negation_seconds+=processor.stats['negation_seconds'];simplify_seconds+=processor.stats['merge_simplify_seconds']
            artifact=tree.artifact();artifact.update(partition=key,graph_version=c.graph_version,
                training_rows=rows.tolist(),training_labels=y.tolist(),
                feature_atoms=[dict(side=a.side,path=a.path,op=a.op,value=json_value(a.value),other_path=a.other_path) for a in selected],
                postprocessing=processor.stats)
            artifacts[repr(key)]=artifact
            new_cache[key]=dict(signature=signature,features=features,coverage=coverage,rules=rules,artifact=artifact)
            all_rules.extend(rules)
        self.partition_cache=new_cache;self.artifacts=artifacts
        # Identical predicates merge actions without semantic expansion.
        merged={}
        for rule in all_rules:merged.setdefault(rule.atoms,set()).update(rule.actions)
        self.rules=tuple(sorted((canonical_rule(atoms,actions,self._rule_language()) for atoms,actions in merged.items()),key=lambda r:r.key))
        inheritance_stats={}
        if self.complete_acl and c.language=='ORAL2':
            self.rules,inheritance_stats=simplify_inherited_policy(self.rules,e,positive,negative,self.search_budget)
        predicted=e.policy(self.rules)
        if not untrained and (positive&~predicted or negative&predicted):raise ValueError('DTRM policy disagrees with confirmed labels')
        self.stats=dict(implementation=self.implementation,variant=self.variant,
            status='insufficient_supervision' if untrained else 'completed',criterion=self.criterion,
            tie_breaker='feature_wsc_then_canonical_key',tie_tolerance=self.tie_tolerance,
            feature_seconds=feature_seconds,tree_fit_seconds=tree_seconds,rule_extraction_seconds=extraction_seconds,
            negation_seconds=negation_seconds,merge_simplify_seconds=simplify_seconds,
            matrix_preparation_seconds=matrix_seconds,constant_deny_partitions=constant_denied,
            mining_seconds=perf_counter()-start-feature_seconds,feature_count=feature_count,node_count=node_count,
            partition_rebuilds=rebuilt,partition_cache_hits=cache_hits,updated_feature_columns=updated_columns,
            full_rebuild_reason=self._rebuild_reason,insufficient_supervision_partitions=untrained,
            unrecovered_training_permissions=(positive&~predicted).bit_count(),confirmed_negative_violations=(negative&predicted).bit_count(),
            permission_sha256=hashlib.sha256(predicted.to_bytes((e.n+7)//8,'little')).hexdigest())
        self.stats.update(inheritance_stats)
        self._changed_fields=set();self._rebuild_reason=None
        return self.rules
