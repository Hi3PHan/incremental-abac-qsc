"""Mine policy assertions directly, without constructing access requests or logs.

The discovery objects below know only received Permit assertions, a public
catalogue, P0, and public Deny/constraints. The separate reviewer owns the fixed
reference policy. JSON provenance never becomes an access-frequency feature.
"""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from dataclasses import asdict, dataclass
from itertools import product
from time import perf_counter

from src.incremental.candidates import CandidateConfig, _candidate_id, _shared_conditions, rank_candidates
from src.incremental.compaction import compact_semantically_subsumed
from src.incremental.demand_graph import DemandGraphStore, EdgeUpdate
from src.incremental.extracted_json import ExtractionInputError
from src.incremental.json_balanced import CatalogueSemantics
from src.incremental.json_mining import encode_entities, materialize, serialize_rule, validate_catalogue
from src.incremental.json_semantics import JsonPolicyEvaluator, canonical, digest
from src.incremental.local_biclique import LocalBicliqueMaintainer
from src.incremental.models import Candidate
from src.incremental.policy import PolicyRule, SemanticCache
from src.incremental.review import oracle_review


PROFILE = 'json-rules-graph-v1'


@dataclass(frozen=True)
class RuleMiningConfig:
    batches: int = 8
    review_per_batch: int = 10
    order_seed: int = 20261025
    holdout_fraction: float = .2
    biclique_min_subjects: int = 2

    def __post_init__(self):
        if self.batches < 1 or self.review_per_batch < 0:
            raise ValueError('positive batch count and nonnegative review budget required')
        if not 0 <= self.holdout_fraction <= 1 or self.biclique_min_subjects < 1:
            raise ValueError('invalid holdout fraction or biclique support')

    def document(self):
        return dict(profile=PROFILE, **asdict(self), global_review_budget=self.batches*self.review_per_batch,
                    graph='distinct received permissions outside P0; insertion only',
                    evidence='JSON assertions; no authorization events or timestamps',
                    grammar='intersection; both sides; no ID attributes; no extra grammar',
                    scoring='stateless EWM-AHP per pool; lambda=.5; stability=1',
                    review='fixed oracle; actual-call budget; refill skips; within-pass witness reuse',
                    feedback_between_passes=False, compaction='semantic subsumption of accepted rules',
                    ground_truth_timeline='fixed')


def candidate_config():
    return CandidateConfig(scoring_mode='ewm_ahp', warmup_batches=1,
                           excluded_subject_attributes=frozenset({'uid', 'id', 'reference_uid'}),
                           excluded_object_attributes=frozenset({'rid', 'id'}))


class PublicRuleDomain:
    """Immutable shared domain derived exclusively from public guards/catalogue."""
    def __init__(self, catalogue, deny_rules, constraints, max_queries=2_000_000):
        validate_catalogue(catalogue)
        if any(r['effect'] != 'Deny' for r in deny_rules):
            raise ExtractionInputError('public domain cannot contain hidden Permit rules')
        self.catalogue = deepcopy(catalogue)
        self.deny_rules = deepcopy(deny_rules)
        self.constraints = deepcopy(constraints)
        _, contexts, verification = materialize(self.deny_rules, self.constraints, self.catalogue, max_queries)
        if verification['issues']:
            raise ExtractionInputError('public guards/catalogue have unresolved semantics')
        self.verification = verification
        self.forbidden = {cid: frozenset(c['denied']) for cid, c in contexts.items()}
        self.contexts = {c['id']: deepcopy(c['attributes']) for c in catalogue['contexts']}


class ReceivedRuleAdapter:
    """Materialize only the assertion handed to receive(), with public guards.

    No reference evaluator, future Permit list or target annotations are accepted
    by this interface. A replayed source ID is idempotent; a revision is an error.
    """
    def __init__(self, domain):
        self.domain = domain
        self.seen = {}
        self.coverage = {}
        self.materialization_calls = 0

    def receive(self, rule):
        key = canonical(rule['id'])
        fingerprint = digest(rule)
        if key in self.seen:
            if self.seen[key] != fingerprint:
                raise ExtractionInputError('source ID repeated with different rule content: ' + key)
            return self.coverage[key], False
        if rule['effect'] != 'Permit':
            raise ExtractionInputError('received batches must contain Permit assertions')
        evaluator = JsonPolicyEvaluator([*self.domain.deny_rules, rule])
        result = {cid: set() for cid in self.domain.contexts}
        cat = self.domain.catalogue
        # Constraints were checked for every subject/object/context in the
        # public domain. This immutable domain cannot change during ingestion.
        for cid, env in self.domain.contexts.items():
            for sid, oid, action in product(cat['subjects'], cat['objects'], sorted(set(rule['actions']))):
                decision = evaluator.decide(cat['subjects'][sid], cat['objects'][oid], env, action)
                if decision.status in ('Conflict', 'Indeterminate'):
                    raise ExtractionInputError(f'received rule {key} has {decision.status} at {(cid, sid, oid, action)}')
                if decision.status == 'Permit':
                    result[cid].add((sid, oid, action))
        result = {cid: frozenset(qs) for cid, qs in result.items()}
        self.seen[key] = fingerprint
        self.coverage[key] = result
        self.materialization_calls += 1
        return result, True


class JsonPermissionGraph(DemandGraphStore):
    """Native permission facts: no AuthorizationRequest/DecisionRecord adapter."""
    def __init__(self, initial_permissions):
        super().__init__()
        self.initial_permissions = frozenset(initial_permissions)
        self.provenance = defaultdict(set)

    @property
    def permissions(self):
        return set(self.provenance)

    def add(self, permissions, source_id):
        updates = []
        for sid, oid, action in sorted(set(permissions)-self.initial_permissions):
            q = sid, oid, action
            if q in self.provenance:
                self.provenance[q].add(source_id)
                continue
            self.provenance[q].add(source_id)
            graph = self.graph_for(action)
            u, o = self.subject_node(sid), self.object_node(oid)
            graph.add_node(u, bipartite=0, entity_id=sid)
            graph.add_node(o, bipartite=1, entity_id=oid)
            graph.add_edge(u, o, source_ids=self.provenance[q])
            updates.append(EdgeUpdate(action, u, o, True))
        return updates

    def document(self):
        return [dict(permission=q, source_ids=sorted(self.provenance[q])) for q in sorted(self.provenance)]


def json_candidates(index, graph, semantics, current):
    """Reuse biclique condition extraction/ranking language with native facts."""
    cfg = candidate_config()
    outstanding = graph.permissions-current
    candidates = {}
    for action in sorted(index):
        for biclique in sorted(index[action], key=lambda b: (tuple(sorted(b.users)), tuple(sorted(b.resources)))):
            users = frozenset(graph.subject_id(u) for u in biclique.users)
            objects = frozenset(graph.object_id(o) for o in biclique.resources)
            sc = _shared_conditions(users, semantics.users, cfg.excluded_subject_attributes)
            oc = _shared_conditions(objects, semantics.objects, cfg.excluded_object_attributes)
            if not sc or not oc:
                continue
            rule = PolicyRule('candidate', sc, oc, frozenset({action}), source='candidate')
            rule = PolicyRule(_candidate_id(rule), sc, oc, rule.actions, source='candidate')
            new = semantics.cover(rule)-current
            matched = new & outstanding
            if not new or not matched:
                continue
            reliability = len(matched)/len(new)
            candidate = Candidate(rule.rule_id, rule, users, objects,
                support=len(matched), demand_coverage=len(matched)/len(outstanding),
                stability=1., diversity=min(1., (len(users)*len(objects))**.5/5),
                expansion_risk=1-reliability, reliability=reliability,
                complexity=min(1., rule.complexity/10), wsc=float(rule.complexity), new_allow_count=len(new))
            candidates[candidate.key] = candidate
    return [candidates[k] for k in sorted(candidates, key=repr)]


def biclique_rows(index):
    return {a: sorted((tuple(sorted(b.users)), tuple(sorted(b.resources))) for b in bs)
            for a, bs in sorted(index.items()) if bs}


class FixedReferenceReviewer:
    """Evaluation/review boundary; never supplied to candidate generation."""
    def __init__(self, rules, users, objects, truth):
        self.rules, self.users, self.objects = rules, users, objects
        self.truth = frozenset(truth)
        self.cache = SemanticCache()

    def valid(self, cover, current):
        new = cover-current
        return bool(new) and new <= self.truth

    def review(self, candidates, current_rules, budget):
        return oracle_review(candidates, current_rules, self.rules, self.users, self.objects, budget,
                             semantic_cache=self.cache, return_counterexamples=True,
                             reuse_within_batch=True, refill_skips=True)


class JsonRuleMiner:
    def __init__(self, domain, context_id, initial_rules, config):
        self.domain, self.context_id, self.config = domain, context_id, config
        self.users = encode_entities(domain.catalogue['subjects'], 'uid')
        self.objects = encode_entities(domain.catalogue['objects'], 'rid')
        self.semantics = CatalogueSemantics(self.users, self.objects)
        self.current_rules = list(initial_rules)
        self.initial = self.permissions()
        self.graph = JsonPermissionGraph(self.initial)
        self.local = LocalBicliqueMaintainer(config.biclique_min_subjects)
        self.cache = SemanticCache()
        self.snapshots = []
        self.audit = []
        self.events = []
        self.steps = []
        self.ever_proposed = set()
        self.ever_valid = set()
        self.seconds = defaultdict(float)
        self.mining_passes = 0
        self.reviewed = self.approved = self.valid_candidates = self.generated_candidates = 0

    def permissions(self):
        return set().union(*(self.semantics.cover(r) for r in self.current_rules))

    def ingest(self, source_permissions):
        started = perf_counter()
        updates = []
        for source_id, permissions in source_permissions:
            updates.extend(self.graph.add(permissions, source_id))
        self.seconds['graph_ingestion'] += perf_counter()-started
        return updates

    def discover(self, mode, updates):
        """Discovery has no reviewer, truth set, labels, or future inputs."""
        started = perf_counter()
        if mode == 'incremental':
            index = self.local.update(self.graph.graphs, updates)
        elif mode == 'global':
            index, _ = self.local.global_recompute(self.graph.graphs)
        else:
            raise ValueError('unknown discovery mode')
        self.seconds['biclique_mining'] += perf_counter()-started
        current = self.permissions()
        started = perf_counter()
        pool = json_candidates(index, self.graph, self.semantics, current)
        self.seconds['candidate_generation'] += perf_counter()-started
        return index, pool

    def run_pass(self, mode, updates, reviewer, batch_id, budget, received_source_ids):
        self.mining_passes += 1
        index, pool = self.discover(mode, updates)
        before = self.permissions()
        if mode == 'incremental':
            started = perf_counter()
            reference, _ = self.local.global_recompute(self.graph.graphs)
            reference_pool = json_candidates(reference, self.graph, self.semantics, before)
            equal_graph = biclique_rows(index) == biclique_rows(reference)
            left = {c.key: (c.support, c.new_allow_count, c.reliability, c.demand_coverage) for c in pool}
            right = {c.key: (c.support, c.new_allow_count, c.reliability, c.demand_coverage) for c in reference_pool}
            equal_candidates = left == right
            self.audit.append(dict(batch=batch_id, exact_bicliques_equal=equal_graph,
                                   exact_candidates_equal=equal_candidates,
                                   bicliques=sum(map(len, index.values())), candidates=len(pool)))
            self.seconds['verification_global_reference'] += perf_counter()-started
            if not (equal_graph and equal_candidates):
                raise RuntimeError('incremental/full-rebuild mismatch on identical evidence and policy')
        started = perf_counter()
        ranked = rank_candidates(pool, candidate_config(), current_batch=0)
        self.seconds['ranking'] += perf_counter()-started
        started = perf_counter()
        valid = {c.candidate_id: reviewer.valid(self.semantics.cover(c.rule), before) for c in ranked}
        self.generated_candidates += len(ranked)
        self.valid_candidates += sum(valid.values())
        for c in ranked:
            self.ever_proposed.update(self.semantics.cover(c.rule))
            if valid[c.candidate_id]:
                self.ever_valid.update(self.semantics.cover(c.rule))
        self.seconds['verification_candidate_labels'] += perf_counter()-started
        started = perf_counter()
        review = reviewer.review(ranked, self.current_rules, budget)
        self.seconds['review'] += perf_counter()-started
        approved = {c.candidate_id for c in review.approved}
        rejected = {c.candidate_id for c in review.rejected}
        skipped = dict(review.skipped)
        witnesses = dict(review.counterexamples)
        replay = set(before)
        for rank, c in enumerate(ranked, 1):
            cover = self.semantics.cover(c.rule)
            new = cover-replay
            decision = ('approved' if c.candidate_id in approved else 'rejected' if c.candidate_id in rejected else
                        'skipped_'+skipped[c.candidate_id] if c.candidate_id in skipped else 'not_reviewed')
            gain = len(new) if decision == 'approved' else 0
            self.events.append(dict(batch=batch_id, candidate_id=c.candidate_id, rank=rank,
                rule=serialize_rule(c.rule), support=c.support, coverage=c.demand_coverage,
                reliability=c.reliability, stability=c.stability, diversity=c.diversity,
                score=c.score, wsc=c.wsc, scoring_weights=c.scoring_weights,
                scoring_values=c.scoring_values, scoring_contributions=c.scoring_contributions,
                new_allow_at_ranking=len(cover-before), actual_new_permission_gain=gain,
                evaluation_valid_before_review=valid[c.candidate_id], review_decision=decision,
                review_counterexample=witnesses.get(c.candidate_id),
                evidence_source_ids=sorted(set().union(*(self.graph.provenance[q] for q in cover & self.graph.permissions)))))
            if decision == 'approved':
                replay.update(new)
        started = perf_counter()
        compact = compact_semantically_subsumed(self.current_rules, self.users, self.objects, semantic_cache=self.cache)
        self.seconds['compaction'] += perf_counter()-started
        started = perf_counter()
        after = self.permissions()
        if replay != after or not after <= reviewer.truth or after & self.domain.forbidden[self.context_id]:
            raise RuntimeError('approval replay, compaction, or reference safety invariant failed')
        if review.reviewed > budget:
            raise RuntimeError('actual review budget exceeded')
        self.seconds['verification_post_update'] += perf_counter()-started
        self.reviewed += review.reviewed
        self.approved += len(review.approved)
        self.snapshots.append(set(after))
        self.steps.append(dict(batch=batch_id, received_source_ids=sorted(received_source_ids),
            received_source_count=len(received_source_ids), graph_permissions=len(self.graph.permissions),
            candidate_count=len(ranked), valid_candidate_count=sum(valid.values()),
            candidate_precision=sum(valid.values())/len(ranked) if ranked else None,
            reviewed=review.reviewed, approved=len(review.approved), skipped=len(review.skipped),
            review_budget=budget, review_precision=len(review.approved)/review.reviewed if review.reviewed else None,
            new_permissions=len(after-before), final_permissions=len(after),
            compaction_removed=compact.removed_count, final_rules=len(self.current_rules),
            final_wsc=sum(r.complexity for r in self.current_rules)))

    def missing_reasons(self, truth):
        return [dict(permission=q, reason='valid_candidate_not_accepted' if q in self.ever_valid else
                     'only_invalid_candidates' if q in self.ever_proposed else 'no_generated_candidate')
                for q in sorted(set(truth)-self.permissions())]

    def export(self):
        return dict(context_id=self.context_id, environment=self.domain.contexts[self.context_id],
            catalogue_sha256=digest(self.domain.catalogue), domain='frozen catalogue only',
            categorical_encoding='canonical JSON scalar tokens', profile=PROFILE,
            reference_aliases=False, rules=[serialize_rule(r) for r in self.current_rules],
            deny_rules=self.domain.deny_rules, constraints=self.domain.constraints)


def semantic_metrics(permissions, truth):
    permissions, truth = set(permissions), set(truth)
    tp = len(permissions & truth)
    precision = tp/len(permissions) if permissions else None
    recall = tp/len(truth) if truth else None
    return dict(true_positive_permissions=tp, false_positive_permissions=len(permissions-truth),
                false_negative_permissions=len(truth-permissions), allowed_permissions=len(permissions),
                truth_permissions=len(truth), semantic_precision=precision, semantic_recall=recall,
                semantic_f1=2*tp/(len(permissions)+len(truth)) if permissions or truth else None)
