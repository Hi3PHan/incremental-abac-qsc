"""Bounded, observable one-predicate specialization; no evaluation inputs."""
from collections import defaultdict, deque
from dataclasses import replace
from math import sqrt


def specialization_children(parents, records, current, users, objects, cache,
                            batch, config, diagnostics=None):
    from .candidates import _candidate_id
    if min(config.specialization_max_per_source, config.specialization_max_per_batch) < 0:
        raise ValueError('specialization budgets must be nonnegative')
    diag = diagnostics if diagnostics is not None else {}
    diag.setdefault('specialization_trace', [])
    diag.setdefault('ancestry', {})

    def count(key, amount=1):
        diag[key] = diag.get(key, 0) + amount

    events = {}
    for record in records:
        identity = record.request.request_id
        if identity in events and events[identity].request != record.request:
            raise ValueError('conflicting original event ID')
        events[identity] = record
    events = list(events.values())
    requested = {r.request.permission for r in events}
    seen_keys = {p.rule.canonical_key for p in parents}
    parent_scopes = {p.candidate_id: frozenset(cache.rule(p.rule, users, objects)) for p in parents}
    semantic_seen = set(parent_scopes.values())
    sources = defaultdict(list)
    for parent in sorted(parents, key=lambda p: (p.rule.complexity, repr(p.rule.canonical_key))):
        origin = (tuple(sorted(parent.rule.actions)), tuple(sorted(parent.source_users)),
                  tuple(sorted(parent.source_objects)))
        cover = parent_scopes[parent.candidate_id]
        parent_new = cover - current
        evidence = [r for r in events if r.request.permission in parent_new]
        options = set()
        for side, catalog, attribute, conditions, excluded in [
            ('subject', users, 'subject_id', parent.rule.subject_conditions, config.excluded_subject_attributes),
            ('object', objects, 'object_id', parent.rule.object_conditions, config.excluded_object_attributes),
        ]:
            present = {name for name, _ in conditions}
            for record in evidence:
                for name, value in catalog[getattr(record.request, attribute)].items():
                    if str(name) in present or str(name).lower() in (excluded | {'uid','rid','id'}) or value is None:
                        continue
                    values = value if isinstance(value, (set, frozenset, list, tuple)) else (value,)
                    for item in values:
                        if item is not None:
                            options.add((side, str(name), str(item)))
        if options:
            sources[origin].append((parent, iter(sorted(options)), cover))
    queues = {key: deque(value) for key, value in sorted(sources.items())}
    used = defaultdict(int)
    total = 0
    children = []
    while queues and total < config.specialization_max_per_batch:
        progressed = False
        for origin in list(queues):
            queue = queues[origin]
            if used[origin] >= config.specialization_max_per_source:
                count('specialization_source_budget_exhausted')
                del queues[origin]
                continue
            proposal = None
            while queue and proposal is None:
                parent, options, parent_cover = queue.popleft()
                try:
                    side, name, value = next(options)
                    proposal = parent, side, name, value, parent_cover
                    queue.append((parent, options, parent_cover))
                except StopIteration:
                    pass
            if proposal is None:
                del queues[origin]
                continue
            if total >= config.specialization_max_per_batch:
                break
            progressed = True
            used[origin] += 1
            total += 1
            count('specialization_proposals')
            parent, side, name, value, parent_cover = proposal
            conditions = tuple(sorted(getattr(parent.rule, side + '_conditions') +
                                      ((name, frozenset({value})),)))
            rule = replace(parent.rule, **{side + '_conditions': conditions})
            rule = replace(rule, rule_id=_candidate_id(rule))
            trace = dict(parent=parent.candidate_id, source=repr(origin), side=side,
                         attribute=name, value=value, candidate_id=rule.rule_id)
            diag['specialization_trace'].append(trace)
            if rule.canonical_key in seen_keys:
                count('specialization_duplicate_canonical'); trace['outcome'] = 'duplicate_canonical'
                continue
            seen_keys.add(rule.canonical_key)
            count('specialization_semantic_requests')
            cover = cache.rule(rule, users, objects)
            new = cover - current
            matching = [r.request for r in events if r.request.permission in new]
            subjects = {r.subject_id for r in matching}
            resources = {r.object_id for r in matching}
            if (not rule.subject_conditions or not rule.object_conditions or
                    not cover < parent_cover or not new or len(subjects) < 2):
                count('specialization_unusable'); trace['outcome'] = 'unusable'
                continue
            fingerprint = frozenset(cover)
            if fingerprint in semantic_seen:
                count('specialization_duplicate_semantics'); trace['outcome'] = 'duplicate_semantics'
                continue
            semantic_seen.add(fingerprint)
            batches = {r.batch_id for r in matching}
            risk = len(new - requested) / len(new)
            child = replace(parent, candidate_id=rule.rule_id, rule=rule,
                source_users=frozenset(subjects), source_objects=frozenset(resources),
                kind='SPECIALIZE', support=len(matching), batches_seen=len(batches),
                stability=min(1., len(batches) / max(1, batch-min(batches)+1)),
                diversity=min(1., sqrt(len(subjects)*len(resources))/5.),
                demand_coverage=len(new & requested)/max(1, len(requested)),
                expansion_risk=risk, reliability=1.-risk, wsc=float(rule.complexity),
                complexity=min(1., rule.complexity/10.), new_allow_count=len(new),
                benefit=0., score=0., scoring_weights={}, scoring_values={}, scoring_contributions={})
            children.append(child)
            count('specialization_retained')
            trace['outcome'] = 'retained'
            diag['ancestry'][rule.rule_id] = dict(kind='direct_specialization', **trace)
        if not progressed:
            break
    if queues and total >= config.specialization_max_per_batch:
        count('specialization_batch_budget_exhausted')
    return children
