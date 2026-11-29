"""Run-time readback of QSC exports using semantics and public review counts."""
from collections import defaultdict
from fractions import Fraction


def audit_run(engine, result, targets, context):
    # Imported only by the isolated worker, after its pinned src is selected.
    from src.incremental.policy import SemanticCache

    users, objects = engine.scenario.users, engine.scenario.objects
    cache = SemanticCache(maxsize=512)
    initial = cache.policy(engine.scenario.initial_policy(), users, objects)
    current = set(initial)
    events = defaultdict(list)
    feature_checks = 0
    for event in engine.ranking_observations:
        if event['stage'] == 'review' and event['candidates']:
            events[event['batch']].append(event)
        bounds = event['normalization']['normalization_bounds']
        for candidate in event['candidates']:
            benefit = 0.
            for name, (low, high) in zip(
                    ['coverage', 'reliability', 'support', 'stability', 'diversity'], bounds):
                raw = candidate['raw'][name]
                expected = .5 if high == low else min(1., max(0., (raw-low)/(high-low)))
                if abs(expected-candidate['normalized'][name]) > 1e-9:
                    raise ValueError('AHP normalization readback mismatch')
                benefit += expected*candidate['weights'][name]
            if (abs(benefit-candidate['benefit']) > 1e-9
                    or abs(benefit/(1+candidate['wsc'])-candidate['score']) > 1e-9):
                raise ValueError('AHP score readback mismatch')
            feature_checks += 1
    # The frame is a serialized view; reconstruct rules with the pinned types.
    from src.abac_parser import Constraint
    from src.incremental.policy import PolicyRule

    def rule(value):
        return PolicyRule(value['rule_id'],
                          tuple((k, frozenset(v)) for k, v in value['subject_conditions']),
                          tuple((k, frozenset(v)) for k, v in value['object_conditions']),
                          frozenset(value['actions']),
                          tuple(Constraint(**v) for v in value.get('constraints', [])),
                          value.get('source', 'existing'))

    all_records = {r['id']: r for frame in engine.completion_frames for r in frame['records']}
    actual_events = {(e["batch"], e["actual_position"]): e for e in context.events}
    verified_feedback = []
    inferred_valid = 0
    actual_total = approved_total = inferred_total = nominal_total = 0
    after_batches = []
    for batch, frame in enumerate(engine.completion_frames):
        truth = cache.policy(engine.scenario.ground_truth_rules(batch), users, objects)
        candidates = {c['candidate_id']: c for c in frame['candidates']}
        pool = dict(candidates)
        requested = {tuple(all_records[i]['permission']) for i in frame['active']}
        compressed = engine.config.compress_rejection_reviews
        nominal = frame['nominal_order'] if compressed else frame['review_order']
        choices = frame['nominal_review_selection'] if compressed else frame['review_selection']
        ranked = events[batch]
        if not (len(nominal) == len(choices) == len(ranked) <= 10
                and len(set(nominal)) == len(nominal)):
            raise ValueError('Nominal K10/trace mismatch')
        rejects = []
        proofs = {}
        actual_order = []
        actual_choices = []
        for position, (identity, choice, event) in enumerate(zip(nominal, choices, ranked), 1):
            outstanding = requested-current
            public = {}
            for ident, candidate in list(pool.items()):
                new = cache.rule(rule(candidate['rule']), users, objects)-current
                n, d = len(new), len(new & outstanding)
                if not n or (n-d)/n > engine.config.max_expansion_risk:
                    expected = 'redundant_skipped' if not n else 'risk_filtered'
                    if frame['outcomes'].get(ident) != expected:
                        raise ValueError('Native gate outcome readback mismatch')
                    del pool[ident]
                else:
                    public[ident] = (n, d)
            scored = {c['candidate_id']: c for c in event['candidates']}
            if scored.keys() != public.keys():
                raise ValueError('Dynamic eligible pool readback mismatch')
            q = {i: Fraction(d*d, n)/(1+Fraction(str(scored[i]['wsc'])))
                 for i, (n, d) in public.items()}
            order = sorted(public, key=lambda i: (
                -q[i], -scored[i]['score'], repr(rule(pool[i]['rule']).canonical_key), i))
            if (identity != order[0] or choice['candidate_id'] != identity
                    or choice['feedback_position'] != position
                    or choice['eligible_count'] != len(public)
                    or choice['AHP_rank'] != next(i for i, c in enumerate(event['candidates'], 1)
                                                if c['candidate_id'] == identity)
                    or [c['candidate_id'] for c in choice['ranking']] != order):
                raise ValueError('Dynamic Q selection readback mismatch')
            for item in choice['ranking']:
                i = item['candidate_id']
                n, d = public[i]
                if ((item['new_allow_count'], item['demand_count']) != (n, d)
                        or (item['q_numerator'], item['q_denominator']) != (q[i].numerator, q[i].denominator)
                        or item['ahp_score'] != scored[i]['score']
                        or abs(scored[i]['raw']['coverage']-d/max(1, len(outstanding))) > 1e-12
                        or abs(scored[i]['raw']['reliability']-d/n) > 1e-12):
                    raise ValueError('Public Q counts/score readback mismatch')
            new = cache.rule(rule(pool[identity]['rule']), users, objects)-current
            delay = 2 if context.scenario == 'negative_feedback_lag2' else 0
            witness = next(((i, scope-current, feedback) for i, scope, feedback, rejected_position in rejects
                            if rejected_position+delay <= position and scope-current and scope-current <= new), None) if compressed else None
            if witness is not None:
                i, residual, feedback = witness
                proof = dict(rejected_candidate_id=i, rejected_feedback_position=feedback,
                             residual_rejected_count=len(residual), candidate_new_allow_count=len(new),
                             nominal_position=position, after_feedback=len(actual_order))
                proofs[identity] = proof
                inferred_valid += int(bool(new and new <= truth))
                if frame['outcomes'][identity] != 'rejection_implied' or not new:
                    raise ValueError('Inferred negative is unsupported or actually valid')
            else:
                actual_order.append(identity)
                if compressed:
                    actual_choices.append(dict(choice, nominal_position=position,
                                               feedback_position=len(actual_order)))
                valid = bool(new and new <= truth)
                from hashlib import sha256
                import json
                key=json.dumps([8675309,context.seed,context.dataset,batch,repr(rule(pool[identity]['rule']).canonical_key)],separators=(',',':')).encode()
                draw=int.from_bytes(sha256(key).digest()[:8],'big');flip=draw*20 < 2**64
                if context.scenario=='false_reject_5pct':approve=valid and not flip
                elif context.scenario=='symmetric_flip_5pct':approve=bool(new) and (not valid if flip else valid)
                elif context.scenario=='stale_truth_lag1batch':
                    stale=cache.policy(engine.scenario.ground_truth_rules(max(0,batch-1)),users,objects)
                    approve=bool(new and new<=stale)
                else:approve=valid
                saved=actual_events[batch,len(actual_order)]
                if not (saved['candidate_id']==identity and saved['true_valid']==valid and saved['approve']==approve
                        and saved['coin_uint64']==draw and saved['new_allow_count']==len(new)
                        and saved['new_invalid_count']==len(new-truth)
                        and saved['false_approval']==bool(approve and not valid)
                        and saved['false_rejection']==bool(not approve and valid)):
                    raise ValueError('Imperfect feedback schedule/readback mismatch')
                verified_feedback.append(saved)
                expected = 'approved' if approve else 'over_granting' if new else 'redundant_rejected'
                if frame['outcomes'][identity] != expected:
                    raise ValueError('Actual reviewer feedback readback mismatch')
                if expected == 'approved':
                    current |= new
                    approved_total += 1
                elif expected == 'over_granting':
                    rejects.append((identity, new, len(actual_order), position))
            del pool[identity]
        if (frame['review_order'] != actual_order or frame.get('rejection_proofs', {}) != proofs
                or {i for i, v in frame['outcomes'].items() if v == 'rejection_implied'} != set(proofs)):
            raise ValueError('Actual/nominal/proof accounting mismatch')
        if compressed and frame['review_selection'] != actual_choices:
            raise ValueError('Actual selection positions mismatch')
        after = cache.policy(result.policy_snapshots[batch], users, objects)
        if current != after or not initial <= after:
            raise ValueError('Policy preservation/whole-NewAllow safety mismatch')
        if (result.batches[batch].reviewed != len(actual_order)
                or result.batches[batch].approved != sum(frame['outcomes'][i] == 'approved' for i in actual_order)):
            raise ValueError('Batch feedback counters mismatch')
        if (frame['generation'].get('q_counters', {}).get('proposals', 0) > 128
                or frame['generation'].get('generalizations_attempted', 0) > 128):
            raise ValueError('Candidate generation cap exceeded')
        actual_total += len(actual_order)
        inferred_total += len(proofs)
        nominal_total += len(nominal)
        after_batches.append(set(after))
    if (actual_total != result.summary['total_reviewed']
            or approved_total != result.summary['total_approved']
            or actual_total+inferred_total != nominal_total):
        raise ValueError('Summary feedback counters mismatch')
    target_by_id = {t['target_id']: t for t in targets}
    for target in engine.holdout_targets:
        i, activation, delta = target['target_id'], target['injection_batch'], target['semantics']
        first = next((b for b in range(activation, len(after_batches)) if delta <= after_batches[b]), None)
        saved = target_by_id[i]
        if (saved['event'] != int(first is not None)
                or saved['duration'] != (first if first is not None else 7)-activation
                or saved['followup'] < 3
                or abs(saved['partial_recovery']-len(delta & current)/len(delta)) > 1e-12):
            raise ValueError('Target metric readback mismatch')
    if len({id(engine.semantic_cache), id(engine.evaluation_semantic_cache),
            id(engine.reviewer_semantic_cache)}) != 3:
        raise ValueError('Algorithm/evaluation/reviewer caches are not isolated')
    if len(verified_feedback)!=len(context.events) or inferred_valid!=sum(e['truly_valid'] for e in context.inferences):
        raise ValueError('Feedback/inference export count mismatch')
    return dict(status='passed',wrongly_inferred_valid_proposals=inferred_valid,actual_feedback=actual_total, actual_approved=approved_total,
                inferred_rejections=inferred_total, nominal_positions=nominal_total,
                batch_count=len(after_batches), ahp_feature_records=feature_checks,
                exact_dynamic_Q_and_actual_feedback_verified=True,
                whole_scope_rejection_certificates_verified=True,
                target_metrics_recomputed=True, policy_P0_and_deployed_policy_reconstructed=True, safety_is_an_output_not_a_precondition=True,
                cache_lanes_distinct=True,
                scope='Independent injected-feedback and trajectory readback. Unsafe approvals/wrong inferences are measured adverse outcomes, not execution errors.')
