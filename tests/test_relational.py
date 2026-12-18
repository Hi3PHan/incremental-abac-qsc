from __future__ import annotations

from dataclasses import replace
import random
from pathlib import Path
import unittest

from src.abac_parser import Constraint
from src.incremental.models import (
    AuthorizationDecisionRecord,
    AuthorizationRequest,
    Decision,
    GroundTruthLabel,
)
from src.incremental.policy import (
    InvalidPredicateData,
    PolicyRule,
    TruthValue,
    constraint_truth,
    rule_matches,
    rule_semantics,
)
from src.incremental.relational import (
    DuplicateRequestError,
    FixedAttributeViolation,
    RelationalConfig,
    RelationalMiner,
)
from src.incremental.semantic_index import PermissionBitmap, SemanticIndex
from src.incremental.evolution import EvolutionConfig, EvolutionScenario
from src.incremental.pipeline import IncrementalExperiment, PipelineConfig
from src.incremental.candidates import CandidateConfig


USERS = {
    "u1": {"uid": "u1", "dept": "A", "region": "R1", "teams": frozenset({"x", "z"})},
    "u2": {"uid": "u2", "dept": "B", "region": "R1", "teams": frozenset({"y"})},
    "u3": {"uid": "u3", "dept": "A", "region": "R2", "teams": frozenset({"x", "y"})},
}
OBJECTS = {
    "o1": {"rid": "o1", "owner": "u1", "project": "x", "region": "R1", "viewers": frozenset({"u2", "u3"})},
    "o2": {"rid": "o2", "owner": "u2", "project": "y", "region": "R1", "viewers": frozenset({"u1"})},
    "o3": {"rid": "o3", "owner": "u3", "project": "z", "region": "R2", "viewers": frozenset({"u1", "u2"})},
}
ROOT = Path(__file__).resolve().parents[1]
SYNTHETIC = ROOT / "datasets" / "relational" / "ownership-membership-tenant.abac"


def deny(
    request_id: str,
    batch: int,
    subject: str,
    obj: str,
    *,
    subject_attributes=None,
    object_attributes=None,
    label=GroundTruthLabel.UNMET_DEMAND,
) -> AuthorizationDecisionRecord:
    request = AuthorizationRequest(
        request_id=request_id,
        batch_id=batch,
        timestamp=batch * 100 + len(request_id),
        subject_id=subject,
        object_id=obj,
        action="read",
        subject_attributes=(
            dict(USERS[subject]) if subject_attributes is None else subject_attributes
        ),
        object_attributes=(
            dict(OBJECTS[obj]) if object_attributes is None else object_attributes
        ),
    )
    return AuthorizationDecisionRecord(
        request=request,
        decision=Decision.DENY,
        policy_version=0,
        ground_truth_label=label,
    )


def ownership_rule(rule_id: str = "ownership") -> PolicyRule:
    return PolicyRule(
        rule_id=rule_id,
        subject_conditions=(),
        object_conditions=(),
        actions=frozenset({"read"}),
        constraints=(Constraint("uid", "eq", "owner"),),
        source="test",
    )


class PredicateSemanticsTests(unittest.TestCase):
    def test_three_valued_truth_table(self):
        eq = Constraint("uid", "eq", "owner")
        self.assertIs(constraint_truth(eq, {}, {}), TruthValue.UNKNOWN)
        self.assertIs(constraint_truth(eq, {"uid": None}, {"owner": None}), TruthValue.UNKNOWN)
        self.assertIs(constraint_truth(eq, {"uid": "u1"}, {}), TruthValue.UNKNOWN)
        self.assertIs(constraint_truth(eq, {"uid": "u1"}, {"owner": "u1"}), TruthValue.TRUE)
        self.assertIs(constraint_truth(eq, {"uid": "1"}, {"owner": 1}), TruthValue.FALSE)
        self.assertFalse(rule_matches(ownership_rule(), {}, {}, "read"))

    def test_empty_membership_is_false_and_bad_shapes_are_invalid(self):
        eq = Constraint("uid", "eq", "owner")
        contains = Constraint("teams", "contains", "project")
        elem_of = Constraint("uid", "elem_of", "viewers")
        self.assertIs(
            constraint_truth(contains, {"teams": frozenset()}, {"project": "x"}),
            TruthValue.FALSE,
        )
        self.assertIs(
            constraint_truth(elem_of, {"uid": "u1"}, {"viewers": frozenset()}),
            TruthValue.FALSE,
        )
        with self.assertRaises(InvalidPredicateData):
            constraint_truth(contains, {"teams": "x"}, {"project": "x"})
        with self.assertRaises(InvalidPredicateData):
            constraint_truth(eq, {"uid": {"u1"}}, {"owner": "u1"})


class BitmapSemanticsTests(unittest.TestCase):
    def test_join_and_enumeration_are_identical(self):
        index = SemanticIndex(USERS, OBJECTS)
        rules = [
            ownership_rule(),
            PolicyRule(
                rule_id="two",
                subject_conditions=(("region", frozenset({"R1"})),),
                object_conditions=(),
                actions=frozenset({"read"}),
                constraints=(
                    Constraint("teams", "contains", "project"),
                    Constraint("region", "eq", "region"),
                ),
            ),
            PolicyRule(
                rule_id="membership",
                subject_conditions=(),
                object_conditions=(),
                actions=frozenset({"read"}),
                constraints=(Constraint("uid", "elem_of", "viewers"),),
            ),
        ]
        for rule in rules:
            bitmap, stats = index.rule(rule)
            self.assertEqual(bitmap, rule_semantics(rule, USERS, OBJECTS))
            self.assertEqual(stats.result_count, len(bitmap))

    def test_bitmap_set_operations(self):
        index = SemanticIndex(USERS, OBJECTS)
        left = index.from_permissions({("u1", "o1", "read"), ("u2", "o2", "read")})
        right = index.from_permissions({("u2", "o2", "read"), ("u3", "o3", "read")})
        self.assertEqual(left | right, {
            ("u1", "o1", "read"), ("u2", "o2", "read"), ("u3", "o3", "read")
        })
        self.assertEqual(left & right, {("u2", "o2", "read")})
        self.assertEqual(left - right, {("u1", "o1", "read")})
        self.assertTrue((left & right).issubset(left))
        self.assertIsInstance(left | right, PermissionBitmap)


class RelationalMinerTests(unittest.TestCase):
    def config(self, **overrides) -> RelationalConfig:
        values = dict(
            operators=("eq",),
            max_constraints=1,
            max_static_conditions=0,
            min_permission_support=2,
            min_batches=2,
            min_subjects=2,
            min_objects=2,
            min_witness_values=2,
        )
        values.update(overrides)
        return RelationalConfig(**values)

    def test_support_is_distinct_permission_not_request_count(self):
        miner = RelationalMiner(
            USERS,
            OBJECTS,
            self.config(
                min_permission_support=1,
                min_batches=1,
                min_subjects=1,
                min_objects=1,
                min_witness_values=1,
            ),
        )
        miner.apply_policy_transaction([], 0)
        first = deny("same", 0, "u1", "o1")
        relabeled_duplicate = replace(
            first, ground_truth_label=GroundTruthLabel.CORRECT_DENY
        )
        retry = deny("retry", 1, "u1", "o1")
        candidates = miner.update_batch(
            [first, first, relabeled_duplicate, retry],
            current_rules=[],
            policy_version=0,
        )
        ownership = next(
            candidate
            for candidate in candidates
            if candidate.rule.constraints[0].u_attr == "uid"
            and candidate.rule.constraints[0].r_attr == "owner"
        )
        self.assertEqual(ownership.support, 1)
        self.assertEqual(ownership.request_count, 2)
        self.assertEqual(ownership.batches_seen, 2)
        table = miner.attribute_pair_cooccurrence()
        pair = table[("read", "uid", "eq", "owner")]
        self.assertEqual(pair.permission_support, 1)
        self.assertEqual(pair.request_count, 2)

    def test_duplicate_id_conflict_and_fixed_catalog_conflict(self):
        miner = RelationalMiner(USERS, OBJECTS, self.config(min_permission_support=1, min_batches=1, min_subjects=1, min_objects=1, min_witness_values=1))
        miner.apply_policy_transaction([], 0)
        record = deny("dup", 0, "u1", "o1")
        miner.update_batch([record], current_rules=[], policy_version=0)
        conflict = deny("dup", 0, "u1", "o2")
        with self.assertRaises(DuplicateRequestError):
            miner.update_batch([conflict], current_rules=[], policy_version=0)
        bad = deny(
            "bad",
            0,
            "u1",
            "o1",
            subject_attributes={**USERS["u1"], "dept": "WRONG"},
        )
        with self.assertRaises(FixedAttributeViolation):
            miner.update_batch([bad], current_rules=[], policy_version=0)

    def test_missing_observation_is_not_filled_from_catalog(self):
        miner = RelationalMiner(USERS, OBJECTS, self.config(min_permission_support=1, min_batches=1, min_subjects=1, min_objects=1, min_witness_values=1))
        miner.apply_policy_transaction([], 0)
        record = deny(
            "missing",
            0,
            "u1",
            "o1",
            subject_attributes={"dept": "A"},
        )
        candidates = miner.update_batch([record], current_rules=[], policy_version=0)
        self.assertFalse(any(
            candidate.rule.constraints[0].u_attr == "uid"
            and candidate.rule.constraints[0].r_attr == "owner"
            for candidate in candidates
        ))

    def test_inconsistent_scalar_set_attribute_is_reported(self):
        users = {key: dict(value) for key, value in USERS.items()}
        users["u2"]["dept"] = frozenset({"B"})
        miner = RelationalMiner(users, OBJECTS, self.config())
        self.assertIn("subject.dept", miner.diagnostics.inconsistent_attributes)

    def test_incremental_equals_recompute_and_policy_add_delete(self):
        miner = RelationalMiner(USERS, OBJECTS, self.config())
        miner.apply_policy_transaction([], 0)
        miner.update_batch(
            [deny("r1", 0, "u1", "o1")],
            current_rules=[],
            policy_version=0,
        )
        self.assertEqual(miner.state_signature(), miner.state_signature(recompute=True))
        active = miner.update_batch(
            [deny("r2", 1, "u2", "o2"), deny("r3", 1, "u3", "o3")],
            current_rules=[],
            policy_version=0,
        )
        self.assertEqual(miner.state_signature(), miner.state_signature(recompute=True))
        self.assertTrue(any(candidate.rule.constraints[0].u_attr == "uid" for candidate in active))

        full = ownership_rule("full")
        miner.apply_policy_transaction([full], 1)
        self.assertEqual(miner.state_signature(), miner.state_signature(recompute=True))
        ownership_state = next(
            state for state in miner.states.values()
            if state.pattern.relations[0].u_attr == "uid"
            and state.pattern.relations[0].r_attr == "owner"
        )
        self.assertFalse(ownership_state.active)

        overlap = PolicyRule(
            rule_id="overlap",
            subject_conditions=(("uid", frozenset({"u1"})),),
            object_conditions=(("rid", frozenset({"o1"})),),
            actions=frozenset({"read"}),
        )
        reactivated = miner.apply_policy_transaction([overlap], 2)
        self.assertEqual(miner.state_signature(), miner.state_signature(recompute=True))
        self.assertTrue(any(candidate.rule.constraints[0].u_attr == "uid" for candidate in reactivated))
        ownership_state = next(
            state for state in miner.states.values()
            if state.pattern.relations[0].u_attr == "uid"
            and state.pattern.relations[0].r_attr == "owner"
        )
        self.assertNotIn(("u1", "o1", "read"), ownership_state.new_permissions)
        self.assertIn(("u2", "o2", "read"), ownership_state.new_permissions)

        # Replacing and re-adding the full rule must deterministically move the
        # same stored candidate back to sleep without new evidence.
        miner.apply_policy_transaction([overlap, full], 3)
        self.assertEqual(miner.state_signature(), miner.state_signature(recompute=True))
        self.assertFalse(ownership_state.active)
        miner.apply_policy_transaction([overlap], 4)
        self.assertEqual(miner.state_signature(), miner.state_signature(recompute=True))
        self.assertTrue(ownership_state.active)

        duplicate_overlap = replace(overlap, rule_id="overlap-duplicate")
        before = frozenset(ownership_state.new_permissions)
        miner.apply_policy_transaction([overlap, duplicate_overlap], 5)
        miner.apply_policy_transaction([duplicate_overlap], 6)
        self.assertEqual(before, frozenset(ownership_state.new_permissions))
        self.assertEqual(miner.state_signature(), miner.state_signature(recompute=True))

    def test_safe_pruning_is_complete_across_event_orders(self):
        records = [
            deny("a", 0, "u1", "o1"),
            deny("b", 0, "u2", "o2"),
            deny("c", 1, "u3", "o3"),
            deny("d", 1, "u1", "o3"),
            deny("e", 2, "u3", "o1"),
        ]
        config = RelationalConfig(
            operators=("eq", "contains", "elem_of"),
            max_constraints=2,
            max_static_conditions=2,
            min_permission_support=2,
            min_batches=1,
            min_subjects=2,
            min_objects=2,
            min_witness_values=1,
        )
        for seed in (42, 7, 123, 2024, 999):
            tape = list(records)
            random.Random(seed).shuffle(tape)
            miner = RelationalMiner(USERS, OBJECTS, config)
            miner.apply_policy_transaction([], 0)
            for record in tape:
                miner.update_batch([record], current_rules=[], policy_version=0)
                self.assertEqual(
                    miner.state_signature(),
                    miner.state_signature(recompute=True),
                    f"incremental mismatch for seed {seed}",
                )

    def test_ground_truth_labels_do_not_affect_discovery(self):
        records = [
            deny("r1", 0, "u1", "o1"),
            deny("r2", 1, "u2", "o2"),
            deny("r3", 1, "u3", "o3"),
        ]
        altered = [replace(record, ground_truth_label=GroundTruthLabel.CORRECT_DENY) for record in records]
        miners = [RelationalMiner(USERS, OBJECTS, self.config()) for _ in range(2)]
        for miner, tape in zip(miners, (records, altered)):
            miner.apply_policy_transaction([], 0)
            miner.update_batch(tape, current_rules=[], policy_version=0)
        self.assertEqual(miners[0].state_signature(), miners[1].state_signature())

    def test_budgeted_reports_truncation_without_partial_semantics(self):
        config = self.config(
            mode="budgeted",
            min_permission_support=1,
            min_batches=1,
            min_subjects=1,
            min_objects=1,
            min_witness_values=1,
            state_expansion_budget=1,
            semantics_budget=1,
        )
        miner = RelationalMiner(USERS, OBJECTS, config)
        miner.apply_policy_transaction([], 0)
        miner.update_batch(
            [deny("r1", 0, "u1", "o1")], current_rules=[], policy_version=0
        )
        self.assertTrue(miner.diagnostics.truncated)
        self.assertLessEqual(miner.diagnostics.semantics_evaluated, 1)

    def test_fixed_request_tape_is_policy_independent(self):
        config = EvolutionConfig(
            total_batches=3,
            requests_per_batch=30,
            seed=42,
            fixed_request_tape=True,
        )
        scenarios = [
            EvolutionScenario.from_abac_file(
                SYNTHETIC,
                config,
                holdout_count=1,
                holdout_scope="relational",
            )
            for _ in range(2)
        ]
        empty_tape = scenarios[0].generate_batch(1, [], 0)
        full_tape = scenarios[1].generate_batch(
            1, scenarios[1].ground_truth_rules(1), 1
        )
        self.assertEqual(
            [record.request.permission for record in empty_tape],
            [record.request.permission for record in full_tape],
        )

    def test_pipeline_merges_relational_candidates_before_ranking(self):
        evolution = EvolutionConfig(
            total_batches=2,
            requests_per_batch=24,
            invalid_request_fraction=0.1,
            unmet_focus_fraction=0.9,
            seed=7,
            fixed_request_tape=True,
        )
        scenario = EvolutionScenario.from_abac_file(
            SYNTHETIC,
            evolution,
            holdout_count=1,
            injection_batches=[0],
            holdout_scope="relational",
        )
        config = PipelineConfig(
            relational=RelationalConfig(
                operators=("eq", "contains", "elem_of"),
                max_constraints=2,
                max_static_conditions=0,
                min_permission_support=2,
                min_batches=1,
                min_subjects=2,
                min_objects=2,
                min_witness_values=1,
            ),
            review_mode="none",
        )
        result = IncrementalExperiment(scenario, config).run()
        self.assertTrue(result.relational_diagnostics)
        self.assertTrue(any(
            event["source"] == "relational"
            for event in result.candidate_events
        ))

    def test_incremental_and_recompute_rank_identically_with_same_calibrator(self):
        evolution = EvolutionConfig(
            total_batches=3,
            requests_per_batch=30,
            invalid_request_fraction=0.1,
            unmet_focus_fraction=0.9,
            seed=123,
            fixed_request_tape=True,
        )
        results = []
        for strategy in ("incremental", "recompute"):
            scenario = EvolutionScenario.from_abac_file(
                SYNTHETIC,
                evolution,
                holdout_count=1,
                injection_batches=[0],
                holdout_scope="relational",
            )
            pipeline = PipelineConfig(
                candidate=CandidateConfig(scoring_mode="ewm_ahp"),
                relational=RelationalConfig(
                    update_strategy=strategy,
                    max_static_conditions=0,
                    min_permission_support=2,
                    min_batches=1,
                    min_subjects=2,
                    min_objects=2,
                    min_witness_values=1,
                ),
                review_mode="none",
            )
            results.append(IncrementalExperiment(scenario, pipeline).run())
        ranked = [
            [
                (event["batch_id"], event["rank"], event["canonical_signature"])
                for event in result.candidate_events
            ]
            for result in results
        ]
        self.assertEqual(ranked[0], ranked[1])
        self.assertEqual(
            results[0].candidate_weight_history,
            results[1].candidate_weight_history,
        )


if __name__ == "__main__":
    unittest.main()
