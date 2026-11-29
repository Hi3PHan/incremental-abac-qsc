"""Opt-in log completion mechanisms. Inputs contain observed evidence, never truth."""
from copy import deepcopy
from dataclasses import asdict, replace
from itertools import zip_longest
from math import sqrt


def refresh_evidence(candidates, records, current, users, objects, cache, batch):
    """A: use unique real promoted events in each candidate's residual scope."""
    events = {}
    for record in records:
        key = record.request.request_id
        if key in events and events[key].request != record.request:
            raise ValueError('conflicting original event ID')
        events[key] = record
    requested = {r.request.permission for r in events.values()}
    for c in candidates:
        new = cache.rule(c.rule, users, objects) - current
        matching = [r.request for r in events.values() if r.request.permission in new]
        if not hasattr(c, 'completion_evidence_before'):
            c.completion_evidence_before = dict(support=c.support, stability=c.stability, diversity=c.diversity)
        batches = {r.batch_id for r in matching}
        subjects = {r.subject_id for r in matching}
        resources = {r.object_id for r in matching}
        lifetime = max(1, batch - min(batches) + 1) if batches else 1
        c.support = len(matching)
        c.batches_seen = len(batches)
        c.stability = min(1., len(batches) / lifetime)
        c.diversity = min(1., sqrt(len(subjects) * len(resources)) / 5.)
        c.demand_coverage = len(new & requested) / max(1, len(requested-current))
        c.expansion_risk = len(new - requested) / len(new) if new else 1.
        c.reliability = 1. - c.expansion_risk
        c.new_allow_count = len(new)
    return candidates


def representation_children(sources, originals, config, users, objects, cache,
                            current, requested, seen_keys, count, ancestry):
    """B: round-robin two equivalent roots; their semantic-call budget is shared."""
    from .candidates import _candidate_id
    result = []
    total = 0
    semantic_seen = {frozenset(cache.rule(c.rule, users, objects)) for c in sources}
    for parent in sources:
        if total >= config.max_generalizations_per_batch:
            count('batch_budget_exhausted'); break
        raw = originals.get(parent.candidate_id, parent.rule)
        roots = [parent.rule]
        if raw.canonical_key != parent.rule.canonical_key:
            if cache.rule(raw, users, objects) != cache.rule(parent.rule, users, objects):
                raise RuntimeError('representation simplification changed permissions')
            roots.append(raw)
        count('representation_roots', len(roots))
        walks = []
        for root in roots:
            predicates = [('subject', i) for i in range(len(root.subject_conditions))]
            predicates += [('object', i) for i in range(len(root.object_conditions))]
            if config.generalization_order == 'reverse_predicates': predicates.reverse()
            walks.append([(root, side, i) for side, i in predicates])
        used = 0
        for pair in zip_longest(*walks):
            for proposal in pair:
                if proposal is None: continue
                if used >= config.max_generalizations_per_rule or total >= config.max_generalizations_per_batch: break
                root, side, index = proposal
                subject, resource = root.subject_conditions, root.object_conditions
                if side == 'subject': subject = subject[:index] + subject[index+1:]
                else: resource = resource[:index] + resource[index+1:]
                if not subject and not resource: continue
                provisional = replace(root, subject_conditions=subject, object_conditions=resource)
                rule = replace(provisional, rule_id=_candidate_id(provisional))
                if rule.canonical_key in seen_keys:
                    count('duplicate_generalization'); continue
                seen_keys.add(rule.canonical_key)
                used += 1; total += 1; count('generalizations_attempted')
                cover = cache.rule(rule, users, objects)
                new = cover - current
                if not new or not (new & requested):
                    count('generalizations_unusable'); continue
                if frozenset(cover) in semantic_seen:
                    count('duplicate_child_semantics'); continue
                semantic_seen.add(frozenset(cover))
                risk = len(new - requested) / len(new)
                child = replace(parent, candidate_id=rule.rule_id, rule=rule,
                    kind='GENERALIZE', demand_coverage=len(new & requested)/max(1,len(requested)),
                    expansion_risk=risk, reliability=1.-risk, wsc=float(rule.complexity),
                    complexity=min(1.,rule.complexity/10.), new_allow_count=len(new),
                    scoring_weights={}, scoring_values={}, scoring_contributions={})
                result.append(child); count('generalizations_retained')
                if ancestry is not None:
                    ancestry[rule.rule_id] = dict(parent=parent.candidate_id, representation=repr(root.canonical_key), side=side,index=index)
            if used >= config.max_generalizations_per_rule or total >= config.max_generalizations_per_batch: break
    return result


class ReviewQueue:
    """C: retain only unreviewed candidates; no oracle labels enter the queue."""
    def __init__(self):
        self.pending = {}
        self.first_seen = {}

    def merge(self, fresh, current, requested, users, objects, cache, batch, risk_limit, graph_store=None):
        merged = dict(self.pending)
        for candidate in fresh:
            key = candidate.rule.canonical_key
            self.first_seen.setdefault(key, batch)
            merged[key] = candidate
        eligible = []
        for key in sorted(merged, key=repr):
            c = deepcopy(merged[key])
            if graph_store is not None:
                from .candidates import _edge_evidence
                from src.biclique import Biclique
                batches = set(); support = 0
                source = Biclique(frozenset(graph_store.subject_node(u) for u in c.source_users),
                                  frozenset(graph_store.object_node(o) for o in c.source_objects))
                for action in sorted(c.rule.actions):
                    count, seen = _edge_evidence(graph_store, action, source)
                    support += count; batches.update(seen)
                if not support: continue
                c.support=support;c.batches_seen=len(batches)
                c.stability=min(1.,len(batches)/max(1,batch-min(batches)+1))
            new = cache.rule(c.rule, users, objects) - current
            overlap = new & requested
            if not new or not overlap: continue
            risk = len(new-requested)/len(new)
            if risk > risk_limit: continue
            c.new_allow_count=len(new); c.expansion_risk=risk; c.reliability=1.-risk
            c.demand_coverage=len(overlap)/max(1,len(requested))
            eligible.append(c)
        waiting = [c for c in eligible if self.first_seen[c.rule.canonical_key] < batch]
        priority = min(waiting, key=lambda c:(self.first_seen[c.rule.canonical_key],
                       -c.demand_coverage,-c.score,repr(c.rule.canonical_key))).candidate_id if waiting else None
        return eligible, priority

    def priority(self, candidates, batch):
        waiting = [c for c in candidates if self.first_seen.get(c.rule.canonical_key,batch) < batch]
        return min(waiting,key=lambda c:(self.first_seen[c.rule.canonical_key],
                   -c.demand_coverage,-c.score,repr(c.rule.canonical_key))).candidate_id if waiting else None

    def finish(self, candidates, outcomes, current, requested, users, objects, cache):
        reviewed = {'approved','over_granting','redundant_rejected'}
        self.pending = {}
        for c in candidates:
            if outcomes.get(c.candidate_id) in reviewed: continue
            new = cache.rule(c.rule,users,objects)-current
            if new and new & requested:
                self.pending[c.rule.canonical_key] = deepcopy(c)
        self.first_seen = {k:v for k,v in self.first_seen.items() if k in self.pending}


def operational_candidate(c):
    return dict(candidate_id=c.candidate_id,rule=asdict(c.rule),kind=c.kind,
        support=c.support,stability=c.stability,diversity=c.diversity,
        coverage=c.demand_coverage,expansion_ratio=c.expansion_risk,
        new_allow_count=c.new_allow_count,wsc=c.wsc,score=c.score,
        source_subjects=sorted(c.source_users),source_objects=sorted(c.source_objects),
        evidence_before=getattr(c,'completion_evidence_before',None))
