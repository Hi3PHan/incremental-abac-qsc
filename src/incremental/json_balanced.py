"""Catalogue-bounded JSON improvements, independent of targets and oracle labels.

Only confirmed reviewer counterexamples, fixed Deny guards, public attributes,
and original observed requests are available to this module.
"""
from collections import defaultdict
from dataclasses import dataclass, replace
from hashlib import sha256
from itertools import product

from src.abac_parser import Constraint
from .models import Candidate
from .policy import PolicyRule, _value_matches, rule_matches
from .relational import RelationalConfig, RelationalMiner


@dataclass(frozen=True)
class BalancedOptions:
    reduce: bool = False
    queue: bool = False
    novel_slots: int = 1
    grammar: bool = False
    refill: bool = False
    extra_limit: int = 100


VARIANTS = {'evidence-v3-r': BalancedOptions(reduce=True),
            'evidence-v3-g': BalancedOptions(grammar=True)}
for _quota in (1, 3, 5):
    VARIANTS[f'evidence-v3-q{_quota}'] = BalancedOptions(queue=True, novel_slots=_quota)
    VARIANTS[f'evidence-v3-rq{_quota}'] = BalancedOptions(reduce=True, queue=True, novel_slots=_quota)
    VARIANTS[f'evidence-v3-rq{_quota}g'] = BalancedOptions(reduce=True, queue=True, novel_slots=_quota, grammar=True)
VARIANTS['evidence-v3-rq3-refill'] = BalancedOptions(reduce=True, queue=True, novel_slots=3, refill=True)
VARIANTS['evidence-v3-rg'] = BalancedOptions(reduce=True, grammar=True)


def rule_id(rule):
    return 'balanced:' + sha256(repr(rule.canonical_key).encode()).hexdigest()[:16]


def reference_aliases(users):
    """Keep raw uid for ACLs; compare references using the same scalar encoding."""
    import json
    return {uid: dict(attrs, reference_uid=json.dumps(uid, ensure_ascii=False, sort_keys=True,
                                                   separators=(',', ':'))) for uid, attrs in users.items()}


class CatalogueSemantics:
    """Factor static predicates by side; exact pair checks for relational rules."""
    def __init__(self, users, objects):
        self.users, self.objects = users, objects
        self.conditions = {}
        self.cache = {}

    def matching(self, side, conditions):
        entities = self.users if side == 'subject' else self.objects
        ids = set(entities)
        for name, values in conditions:
            key = side, name, values
            if key not in self.conditions:
                self.conditions[key] = {i for i, a in entities.items()
                                        if name in a and _value_matches(a[name], values)}
            ids &= self.conditions[key]
        return ids

    def cover(self, rule):
        key = rule.canonical_key
        if key not in self.cache:
            permissions = product(self.matching('subject', rule.subject_conditions),
                                  self.matching('object', rule.object_conditions), rule.actions)
            self.cache[key] = frozenset(q for q in permissions if not rule.constraints or
                rule_matches(rule, self.users[q[0]], self.objects[q[1]], q[2]))
        return self.cache[key]

    def reduce(self, candidate):
        rule = candidate.rule
        expected = self.cover(rule)
        for side in ('subject_conditions', 'object_conditions'):
            for condition in sorted(getattr(rule, side)):
                remaining = tuple(c for c in getattr(rule, side) if c != condition)
                if not remaining:
                    continue
                proposal = replace(rule, **{side: remaining})
                if self.cover(proposal) == expected:
                    rule = proposal
        rule = replace(rule, rule_id=rule_id(rule))
        assert self.cover(rule) == expected
        return replace(candidate, candidate_id=rule.rule_id, rule=rule, wsc=float(rule.complexity),
                       complexity=min(1., rule.complexity / 10.))


class BalancedDiscovery:
    def __init__(self, options, users, objects):
        self.options = options
        self.semantics = CatalogueSemantics(users, objects)
        self.pending = {}
        self.first_seen = {}
        self.provenance = defaultdict(set)
        self.reductions = []
        self.extra_trace = []
        self.relational = None
        if options.grammar:
            relations = [('reference_uid', 'eq', 'owner'), ('department', 'eq', 'department'),
                         ('teaches', 'contains', 'course'), ('taking', 'contains', 'course'),
                         ('completed', 'contains', 'course')]
            relations = tuple((s, op, o) for s, op, o in relations if
                              any(s in a for a in users.values()) and any(o in a for a in objects.values()))
            self.relational = RelationalMiner(users, objects, RelationalConfig(
                max_constraints=1, max_static_conditions=2, allowed_relations=relations,
                excluded_static_subject_attributes=frozenset(set().union(*(set(a) for a in users.values())) - {'role', 'department'}),
                excluded_static_object_attributes=frozenset(set().union(*(set(a) for a in objects.values())) - {'type'})))

    def evidence(self, rule, records, current, batch):
        cover = self.semantics.cover(rule)
        matched = list({r.request.request_id:r for r in records if r.request.permission in cover}.values())
        permissions = {r.request.permission for r in matched}
        subjects = frozenset(q[0] for q in permissions)
        objects = frozenset(q[1] for q in permissions)
        batches = {r.request.batch_id for r in matched}
        new = cover - current
        if not new or not (new & permissions):
            return None
        return dict(source_users=subjects, source_objects=objects, support=len(permissions),
                    request_count=len(matched), batches_seen=len(batches),
                    demand_coverage=len(new & permissions) / max(1, len({r.request.permission for r in records})),
                    stability=len(batches) / max(1, batch-min(batches)+1),
                    diversity=min(1., (len(subjects)*len(objects))**.5/5),
                    reliability=len(new & permissions)/len(new),
                    expansion_risk=1-len(new & permissions)/len(new), new_allow_count=len(new))

    def extra(self, parents, admitted, records, current_rules, current, feedback, forbidden, batch, version):
        if not self.options.grammar:
            return []
        self.relational.apply_policy_transaction(current_rules, version) if version > self.relational.policy_version else None
        candidates = list(self.relational.update_batch(admitted, current_rules=current_rules, policy_version=version))
        rejected = set(feedback)
        for parent in parents:
            rule = parent.rule
            if len(rule.subject_conditions)+len(rule.object_conditions) > 2:
                continue
            cover = self.semantics.cover(rule)
            witnesses = (cover - current) & (rejected | forbidden)
            if not witnesses:
                continue
            atoms = set()
            for record in records:
                if record.request.permission not in cover:
                    continue
                for side, attrs in [('subject', record.request.subject_attributes), ('object', record.request.object_attributes)]:
                    for name, value in attrs.items():
                        if name in {'uid', 'rid', 'id', 'reference_uid'}:
                            continue
                        for token in value if isinstance(value, (set, frozenset)) else (value,):
                            if token is not None:
                                atoms.add((side, name, token))
            for side, name, token in sorted(atoms, key=repr):
                attr = side+'_conditions'
                if any(k == name for k, _ in getattr(rule, attr)):
                    continue
                refined = replace(rule, **{attr: tuple(sorted((*getattr(rule, attr), (name, frozenset({token})))) )})
                if self.semantics.cover(refined) & witnesses:
                    continue
                evidence = self.evidence(refined, records, current, batch)
                if not evidence or evidence['support'] < 4 or evidence['batches_seen'] < 2 or min(len(evidence['source_users']), len(evidence['source_objects'])) < 2:
                    continue
                refined = replace(refined, rule_id=rule_id(refined))
                candidates.append(Candidate(refined.rule_id, refined, source='refinement',
                    wsc=float(refined.complexity), complexity=min(1., refined.complexity/10), **evidence))
        unique = {c.key: c for c in candidates}
        ordered = sorted(unique.values(), key=lambda c: (-c.support, -c.batches_seen, repr(c.key)))
        self.extra_trace.append(dict(batch=batch, proposed=len(ordered), emitted=min(len(ordered), self.options.extra_limit),
                                     truncated=len(ordered)>self.options.extra_limit))
        return ordered[:self.options.extra_limit]

    def prepare(self, candidates, records, current, batch):
        pool = list(candidates)
        if self.options.queue:
            pool.extend(self.pending.values())
        retained = {}
        for original in pool:
            c = self.semantics.reduce(original) if self.options.reduce else replace(original)
            cover = self.semantics.cover(c.rule)
            new = cover-current
            if not new:
                continue
            self.provenance[c.candidate_id].add(original.candidate_id)
            if self.options.reduce:
                self.reductions.append(dict(batch=batch, original=original.candidate_id, reduced=c.candidate_id,
                                            before_wsc=original.wsc, after_wsc=c.wsc, equivalent=True))
            if self.options.queue:
                evidence = self.evidence(c.rule, records, current, batch)
                if evidence is None:
                    continue
                c = replace(c, **evidence)
            # Reduction also merges equivalent additions, without summing evidence.
            key = new if self.options.reduce else c.key
            old = retained.get(key)
            if old is None or (c.wsc, -c.support, repr(c.key)) < (old.wsc, -old.support, repr(old.key)):
                retained[key] = c
                if old is not None:
                    self.provenance[c.candidate_id].update(self.provenance[old.candidate_id])
            elif old is not None:
                self.provenance[old.candidate_id].update(self.provenance[c.candidate_id])
        result = list(retained.values())
        if self.options.queue:
            self.pending = {c.key: replace(c) for c in result}
            for c in result:
                self.first_seen.setdefault(c.key, batch)
            self.first_seen = {k: v for k, v in self.first_seen.items() if k in self.pending}
        return result

    def order(self, candidates, top_k):
        from .json_improvements import diverse_review_order
        if not self.options.queue or not candidates:
            return diverse_review_order(candidates, top_k)
        oldest = min(candidates, key=lambda c: (self.first_seen[c.key], -c.score, repr(c.key)))
        rest = [c for c in candidates if c.key != oldest.key]
        # The old scheduler recognises the short-pattern stream by source name.
        novel = {'static_pattern', 'refinement', 'relational'}
        graph = [c for c in rest if c.source not in novel]
        short = [c for c in rest if c.source in novel]
        quota = self.options.novel_slots - (oldest.source in novel)
        slots = max(0, top_k-1)
        first = graph[:slots-quota] + short[:quota]
        seen = {c.candidate_id for c in first}
        tail = [c for c in rest if c.candidate_id not in seen]
        return [oldest, *first, *tail]

    def reviewed(self, review):
        for c in (*review.approved, *review.rejected):
            self.pending.pop(c.key, None)
            self.first_seen.pop(c.key, None)
