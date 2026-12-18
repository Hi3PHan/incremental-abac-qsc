from src.incremental.review import oracle_review
from src.incremental.models import Candidate
from src.incremental.policy import PolicyRule, policy_semantics
from src.incremental.compaction import compact_semantically_covered


def rule(name, values, source='accepted'):
    return PolicyRule(name, (('group', frozenset(values)),), (), frozenset({'read'}), source=source)


def test_reuse_skips_without_backfill_or_extra_feedback():
    users = {v: {'group': v} for v in 'abc'}
    objects = {'o': {}}
    rules = [rule('bad', 'ab'), rule('same_bad', 'abc'), rule('good', 'a'), rule('duplicate', 'a'), rule('outside', 'c')]
    candidates = [Candidate(r.rule_id, r, frozenset(), frozenset()) for r in rules]
    current = []
    result = oracle_review(candidates, current, [rules[2], rules[4]], users, objects, 4,
                           return_counterexamples=True, reuse_within_batch=True)
    assert result.reviewed == 2
    assert len(result.counterexamples) == 1
    assert result.skipped == (('same_bad', 'known_counterexample'), ('duplicate', 'redundant'))
    assert [c.candidate_id for c in result.approved] == ['good']
    assert policy_semantics(current, users, objects) == {('a', 'o', 'read')}


def test_union_compaction_sequential_preserves_coverage_and_base():
    users = {v: {'group': v} for v in 'abc'}
    objects = {'o': {}}
    base = rule('base', 'a', source='existing')
    current = [base, rule('ab', 'ab'), rule('bc', 'bc'), rule('ac', 'ac')]
    before = policy_semantics(current, users, objects)
    result = compact_semantically_covered(current, users, objects)
    assert result.removed_count >= 1
    assert base in current
    assert policy_semantics(current, users, objects) == before
    assert not compact_semantically_covered(current, users, objects).removed


def test_pipeline_v3_preserves_fixed_catalog_safety_and_review_accounting():
    from pathlib import Path
    from src.incremental.evolution import EvolutionConfig, EvolutionScenario
    from src.incremental.pipeline import IncrementalExperiment, PipelineConfig
    from src.incremental.relational import RelationalConfig
    dataset = Path(__file__).resolve().parents[1] / 'datasets/relational/ownership-membership-tenant.abac'
    scenario = EvolutionScenario.from_abac_file(
        dataset, EvolutionConfig(total_batches=8, requests_per_batch=120, seed=37, fixed_request_tape=True),
        holdout_count=2, holdout_scope='relational', require_nonredundant_holdouts=True,
    )
    result = IncrementalExperiment(scenario, PipelineConfig(
        relational=RelationalConfig(enabled=True), counterexample_feedback=True,
        reuse_within_batch=True, semantic_union_compaction=True,
    )).run()
    for batch in result.batches:
        events = [e for e in result.candidate_events if e['batch_id'] == batch.batch_id]
        reviewed = [e for e in events if e['review_decision'] in ('approved', 'rejected')]
        skipped = [e for e in events if e['review_decision'].startswith('skipped_')]
        assert len(reviewed) == batch.reviewed
        assert len(skipped) == batch.review_skipped
        assert len(reviewed) + len(skipped) <= 10
        assert all(e['rank'] <= 10 for e in reviewed + skipped)
        assert all(e['review_counterexample'] == 'None' for e in skipped)
        assert batch.policy_precision == 1
    assert result.summary['total_review_skipped'] > 0
