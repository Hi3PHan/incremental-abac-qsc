"""Observable scope-guided pattern search; no evaluation inputs or file access."""
from collections import defaultdict, deque
from fractions import Fraction
from time import perf_counter
import hashlib

PARAMETERS = dict(min_distinct_subjects=2, max_literals=4, max_atoms_per_action=96,
                  beam_per_side_shape=8, max_intersections_per_batch=65536,
                  max_proposals_per_batch=128, excluded_attributes=['id', 'uid', 'rid'])
PROFILES = ('D0', 'Q-select', 'Q-search')
TRACE_COLUMNS = ['atom_indices', 'status', 'promoted_support', 'demand_count',
                 'new_allow_count', 'q_numerator', 'q_denominator', 'beam_rank',
                 'proposal_bucket_rank', 'proposal_ordinal']


def atom_values(attrs, side):
    for key, value in sorted(attrs.items()):
        if key.lower() in PARAMETERS['excluded_attributes'] or value is None:
            continue
        values = value if isinstance(value, (list, set, frozenset, tuple)) else [value]
        for item in sorted(set(map(str, values))):
            yield side, key, item


def rule_from_atoms(atoms, action, rule_type):
    subject = tuple((k, frozenset({v})) for side, k, v in atoms if side == 'subject')
    obj = tuple((k, frozenset({v})) for side, k, v in atoms if side == 'object')
    provisional = rule_type('direct', subject, obj, frozenset({action}), source='direct-pattern')
    identity = 'direct:' + hashlib.sha1(repr(provisional.canonical_key).encode()).hexdigest()[:12]
    return rule_type(identity, subject, obj, frozenset({action}), source='direct-pattern')


class ScopeCounter:
    """Exact counts from subject/object bitsets and public current-policy semantics.

    Native policy evaluation handles existing constraints. Search rules have no
    constraints; their product scopes are counted without allocating triples.
    """
    def __init__(self, users, objects, rules):
        from src.incremental.policy import AttributeBitsetIndex, SemanticCache
        started = perf_counter()
        self.users, self.objects = users, objects
        self.subject = AttributeBitsetIndex(users)
        self.resource = AttributeBitsetIndex(objects)
        self.object_positions = {o: i for i, o in enumerate(self.resource.ids)}
        self.cache = SemanticCache(maxsize=16)
        self.rules = tuple(rules)
        self._before = None
        self.allowed = defaultdict(dict)
        for rule in self.rules:
            if rule.constraints:
                # Preserve native relational and missing-attribute semantics.
                for u, o, a in self.cache.rule(rule, users, objects):
                    self.allowed[a][u] = self.allowed[a].get(u, 0) | (1 << self.object_positions[o])
            else:
                sb = self.subject.matching_bits(rule.subject_conditions)
                ob = self.resource.matching_bits(rule.object_conditions)
                while sb:
                    bit = sb & -sb; sb ^= bit
                    u = self.subject.ids[bit.bit_length() - 1]
                    for a in rule.actions:
                        self.allowed[a][u] = self.allowed[a].get(u, 0) | ob
        self.allowed_groups = {}
        positions = {u: i for i, u in enumerate(self.subject.ids)}
        for action, rows in self.allowed.items():
            groups = {}
            for u, objects_mask in rows.items():
                if objects_mask:
                    groups[objects_mask] = groups.get(objects_mask, 0) | (1 << positions[u])
            self.allowed_groups[action] = tuple(groups.items())
        self.groups_counted = 0
        self.semantic_counts = {}
        self.side_masks = {}
        self.semantic_hits = 0
        self.counts = {}; self.requests = self.hits = self.rows_counted = 0
        self.lookup_seconds = self.materialize_seconds = 0.
        self.initialization_seconds = perf_counter() - started
        self.materializations = 0

    @property
    def before(self):
        # Compatibility/debug interface; search itself does not allocate triples.
        if self._before is None:
            self._before = self.cache.policy(self.rules, self.users, self.objects)
        return self._before

    def covered(self, permission):
        u, o, action = permission
        position = self.object_positions.get(o)
        return position is not None and bool(self.allowed.get(action, {}).get(u, 0) & (1 << position))

    def count_demand(self, action, sb, ob, outstanding_rows):
        demand = 0
        rows = outstanding_rows.get(action, {})
        while sb:
            bit = sb & -sb; sb ^= bit
            u = self.subject.ids[bit.bit_length() - 1]
            demand += (ob & rows.get(u, 0)).bit_count()
        return demand

    def measure(self, action, atoms):
        self.requests += 1
        key = action, atoms
        if key in self.counts:
            self.hits += 1
            return self.counts[key]
        started = perf_counter()
        sides = []
        for side, index in [('subject', self.subject), ('object', self.resource)]:
            conditions = tuple((k, v) for s, k, v in atoms if s == side)
            side_key = side, conditions
            if side_key not in self.side_masks:
                self.side_masks[side_key] = index.matching_bits([(k, frozenset({v})) for k, v in conditions])
            sides.append(self.side_masks[side_key])
        sb, ob = sides
        semantic_key = action, sb, ob
        if semantic_key in self.semantic_counts:
            self.semantic_hits += 1
            result = self.semantic_counts[semantic_key]
        else:
            n = sb.bit_count() * ob.bit_count()
            groups = self.allowed_groups.get(action, ())
            if len(groups) <= sb.bit_count():
                for allowed_objects, subjects_mask in groups:
                    matching_subjects = (sb & subjects_mask).bit_count()
                    n -= matching_subjects * (ob & allowed_objects).bit_count()
                    self.groups_counted += 1
            else:
                pending = sb; allowed = self.allowed.get(action, {})
                while pending:
                    bit = pending & -pending; pending ^= bit
                    u = self.subject.ids[bit.bit_length() - 1]
                    n -= (ob & allowed.get(u, 0)).bit_count()
                    self.rows_counted += 1
            result = n, sb, ob
            self.semantic_counts[semantic_key] = result
        self.counts[key] = result
        self.lookup_seconds += perf_counter() - started
        return result

    def signature(self, action, sb, ob):
        rows = []; pending = sb
        while pending:
            bit = pending & -pending; pending ^= bit
            u = self.subject.ids[bit.bit_length() - 1]
            new = ob & ~self.allowed.get(action, {}).get(u, 0)
            if new:
                rows.append((u, new))
        return action, tuple(rows)

    def materialize(self, rule):
        started = perf_counter(); self.materializations += 1
        new = self.cache.rule(rule, self.users, self.objects) - self.before
        self.materialize_seconds += perf_counter() - started
        return new

    def info(self):
        return dict(scope_count_requests=self.requests, scope_count_hits=self.hits,
                    scope_count_misses=len(self.counts), policy_rows_counted=self.rows_counted,
                    policy_groups_counted=self.groups_counted, semantic_scope_count_hits=self.semantic_hits, semantic_scope_count_misses=len(self.semantic_counts),
                    side_mask_entries=len(self.side_masks), initialization_seconds=self.initialization_seconds,
                    scope_lookup_seconds=self.lookup_seconds,
                    final_materializations=self.materializations,
                    materialize_seconds=self.materialize_seconds,
                    native_semantic_cache=self.cache.info())


def generate(users, objects, current_rules, promoted_permissions, outstanding_permissions,
             profile, risk_limit, rule_type, parameters=None, *, allow_single_subject_multi_object=False):
    if profile not in PROFILES:
        raise ValueError(profile)
    limits = dict(PARAMETERS if parameters is None else parameters)
    if limits['min_distinct_subjects'] != 2:
        raise ValueError('The pilot fixes minimum distinct subjects at two')
    started = perf_counter(); counts = defaultdict(int)
    observed = set(map(tuple, promoted_permissions)); outstanding = set(map(tuple, outstanding_permissions))
    scope = ScopeCounter(users, objects, current_rules)
    assert not any(scope.covered(p) for p in outstanding) and outstanding <= observed
    outstanding_rows = defaultdict(dict)
    for u, o, action in outstanding:
        outstanding_rows[action][u] = outstanding_rows[action].get(u, 0) | (1 << scope.object_positions[o])
    action_state = {}
    for action in sorted({a for _, _, a in observed}):
        transactions = sorted(p for p in observed if p[2] == action)
        atom_masks = defaultdict(int); subject_masks = defaultdict(int)
        for index, (u, o, _) in enumerate(transactions):
            bit = 1 << index; subject_masks[u] |= bit
            for atom in list(atom_values(users[u], 'subject')) + list(atom_values(objects[o], 'object')):
                atom_masks[atom] |= bit
        unmet = sum(1 << i for i, p in enumerate(transactions) if p in outstanding)
        def eligible(mask):
            if not mask or not mask & unmet:
                return False
            first = (mask & -mask).bit_length() - 1
            return bool(mask & ~subject_masks[transactions[first][0]]) or (allow_single_subject_multi_object and mask.bit_count()>=2)
        atoms = [a for a, mask in atom_masks.items() if eligible(mask)]
        atoms.sort(key=lambda a: (-(atom_masks[a] & unmet).bit_count(), -atom_masks[a].bit_count(), a))
        counts['frequent_atoms_before_cap'] += len(atoms)
        counts['atoms_truncated'] += max(0, len(atoms) - limits['max_atoms_per_action'])
        atoms = sorted(atoms[:limits['max_atoms_per_action']])
        masks = [atom_masks[a] for a in atoms]
        action_state[action] = dict(transactions=transactions, subjects=dict(subject_masks),
            atoms=atoms, masks=masks, unmet=unmet, frontier=[((i,), m) for i, m in enumerate(masks)],
            trace=[], rows={})
    pools = defaultdict(list)

    def describe(action, state, node):
        ids, mask = node
        if ids in state['rows']:
            return state['rows'][ids]
        atoms = tuple(state['atoms'][i] for i in ids)
        n, _, _ = scope.measure(action, atoms)
        d = (mask & state['unmet']).bit_count()
        assert n >= d > 0, (action, atoms, n, d)
        row = [list(ids), 'eligible', mask.bit_count(), d, n, d*d,
               n * (len(ids) + 2), None, None, None]
        state['trace'].append(row); state['rows'][ids] = row
        return row

    def native_score(state, node):
        ids, mask = node
        return (-(mask & state['unmet']).bit_count(), -mask.bit_count(), tuple(state['atoms'][i] for i in ids))

    q_keys = {}
    def q_score(action, state, node):
        ids, _ = node; key = action, ids
        if key not in q_keys:
            row = describe(action, state, node)
            rule = rule_from_atoms(tuple(state['atoms'][i] for i in ids), action, rule_type)
            q_keys[key] = (-Fraction(row[5], row[6]), -row[3], -row[2], rule.canonical_key)
        return q_keys[key]

    def extensions(state):
        for ids, mask in state['frontier']:
            used = {state['atoms'][i][:2] for i in ids}
            for i in range(ids[-1] + 1, len(state['atoms'])):
                if state['atoms'][i][:2] not in used:
                    yield ids + (i,), mask & state['masks'][i]

    for action, state in action_state.items():
        for node in state['frontier']:
            describe(action, state, node)
    for length in range(2, limits['max_literals'] + 1):
        iterators = {a: iter(extensions(s)) for a, s in action_state.items()}
        pending = deque(sorted(iterators)); found = defaultdict(list)
        while pending and counts['intersections'] < limits['max_intersections_per_batch']:
            action = pending.popleft(); state = action_state[action]
            try:
                node = next(iterators[action])
            except StopIteration:
                continue
            pending.append(action); counts['intersections'] += 1
            ids, mask = node
            if not mask or not mask & state['unmet']:
                state['trace'].append([list(ids), 'empty_or_no_outstanding', mask.bit_count(),
                                       (mask & state['unmet']).bit_count(), None, None, None, None, None, None])
                counts['empty_or_no_outstanding'] += 1; continue
            first = (mask & -mask).bit_length() - 1
            if not mask & ~state['subjects'][state['transactions'][first][0]] and not (allow_single_subject_multi_object and mask.bit_count()>=2):
                state['trace'].append([list(ids), 'single_subject', mask.bit_count(),
                                       (mask & state['unmet']).bit_count(), None, None, None, None, None, None])
                counts['single_subject_rejected'] += 1; continue
            describe(action, state, node); found[action].append(node)
            if {state['atoms'][i][0] for i in ids} == {'subject', 'object'}:
                pools[action, length].append(node); counts['frequent_both_side_patterns'] += 1
        if pending:
            counts['intersection_budget_exhausted'] = 1
        for action, state in action_state.items():
            buckets = defaultdict(list)
            for node in found[action]:
                buckets[sum(state['atoms'][i][0] == 'subject' for i in node[0])].append(node)
            state['frontier'] = []
            for shape in sorted(buckets):
                key = (lambda n: q_score(action, state, n)) if profile == 'Q-search' else (lambda n: native_score(state, n))
                ordered = sorted(buckets[shape], key=key)
                for rank, node in enumerate(ordered, 1):
                    state['rows'][node[0]][7] = rank
                state['frontier'].extend(ordered[:limits['beam_per_side_shape']])
            counts['beam_states_dropped'] += sum(max(0, len(v) - limits['beam_per_side_shape']) for v in buckets.values())
        if counts['intersection_budget_exhausted']:
            break
    queues = {}
    for key, nodes in pools.items():
        action, _ = key; state = action_state[action]
        scorer = (lambda n: native_score(state, n)) if profile == 'D0' else (lambda n: q_score(action, state, n))
        ordered = sorted(nodes, key=scorer)
        for rank, node in enumerate(ordered, 1):
            state['rows'][node[0]][8] = rank
        queues[key] = deque(ordered)
    pending = deque(sorted(queues, key=lambda k: (k[1], k[0])))
    candidates = []; seen = set(); proposal_trace = []
    while pending and counts['proposals'] < limits['max_proposals_per_batch']:
        key = pending.popleft(); queue = queues[key]
        if not queue:
            continue
        node = queue.popleft()
        if queue:
            pending.append(key)
        action, length = key; state = action_state[action]; ids, mask = node
        atoms = tuple(sorted(state['atoms'][i] for i in ids)); counts['proposals'] += 1
        row = state['rows'][ids]; row[9] = counts['proposals']
        proposal = rule_from_atoms(atoms, action, rule_type)
        exported = dict(rule_id=proposal.rule_id,
            subject_conditions=[(k, sorted(v)) for k, v in proposal.subject_conditions],
            object_conditions=[(k, sorted(v)) for k, v in proposal.object_conditions],
            actions=sorted(proposal.actions), constraints=[], source=proposal.source)
        n, sb, ob = scope.measure(action, atoms)
        demand = scope.count_demand(action, sb, ob, outstanding_rows)
        assert demand == row[3] and 0 <= demand <= n
        trial = dict(ordinal=counts['proposals'], candidate_id=proposal.rule_id, rule=exported,
            new_allow_count=n, q_numerator=row[5], q_denominator=row[6], Q=row[5]/row[6],
            demand_count=row[3], search_atom_indices=list(ids), action=action)
        proposal_trace.append(trial)
        if not n or not demand:
            trial['status'] = 'no_new_allow_or_demand'; counts['no_new_allow_or_demand'] += 1; continue
        risk = (n - demand) / n; trial['expansion_risk'] = risk
        if risk > risk_limit:
            trial['status'] = 'risk_gate_rejected'; counts['risk_gate_rejected'] += 1; continue
        signature = scope.signature(action, sb, ob)
        if signature in seen:
            trial['status'] = 'semantic_duplicate'; counts['semantic_duplicates'] += 1; continue
        seen.add(signature); trial['status'] = 'retained'
        support = [p for i, p in enumerate(state['transactions']) if mask & (1 << i)]
        assert len({u for u, _, _ in support}) >= 2 or (allow_single_subject_multi_object and len({o for _,o,_ in support})>=2)
        candidates.append(dict(candidate_id=proposal.rule_id, rule=exported, literals=atoms,
            evidence_permissions=sorted(support), distinct_subjects=len({u for u, _, _ in support}),
            outstanding_evidence=len(set(support) & outstanding), new_allow_count=n, expansion_risk=risk))
    if pending:
        counts['proposal_budget_exhausted'] = 1
    return dict(candidates=candidates, proposal_trace=proposal_trace, counters=dict(counts),
        elapsed_seconds=perf_counter()-started, scope_accounting=scope.info(), parameters=limits,
        profile=profile, labels_used=False,
        trace_columns=TRACE_COLUMNS, parent_definition='atom_indices[:-1]; singleton parent is root',
        search_trace={a:dict(atoms=s['atoms'], rows=s['trace']) for a, s in action_state.items()},
        evidence_scope='Unique promoted permissions; at least two subjects; current outstanding overlap')
