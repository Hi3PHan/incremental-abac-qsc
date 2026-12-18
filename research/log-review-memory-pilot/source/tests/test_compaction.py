from __future__ import annotations

import unittest

from src.incremental.compaction import compact_semantically_subsumed
from src.incremental.policy import PolicyRule, SemanticCache, policy_semantics


USERS = {
    "u1": {"department": "A", "team": "x"},
    "u2": {"department": "A", "team": "y"},
}
OBJECTS = {
    "o1": {"type": "doc"},
    "o2": {"type": "doc"},
}


def rule(
    rule_id: str,
    subject_conditions,
    *,
    source: str = "accepted",
) -> PolicyRule:
    return PolicyRule(
        rule_id=rule_id,
        subject_conditions=subject_conditions,
        object_conditions=(("type", frozenset({"doc"})),),
        actions=frozenset({"read"}),
        source=source,
    )


class SemanticCompactionTests(unittest.TestCase):
    def test_removes_accepted_rule_subsumed_by_broader_rule(self) -> None:
        narrow = rule(
            "accepted:narrow",
            (
                ("department", frozenset({"A"})),
                ("team", frozenset({"x"})),
            ),
        )
        broad = rule(
            "accepted:broad",
            (("department", frozenset({"A"})),),
        )
        current = [narrow, broad]
        semantics_before = policy_semantics(current, USERS, OBJECTS)

        result = compact_semantically_subsumed(
            current, USERS, OBJECTS, semantic_cache=SemanticCache()
        )

        self.assertEqual((narrow,), result.removed)
        self.assertEqual([broad], current)
        self.assertEqual(
            semantics_before,
            policy_semantics(current, USERS, OBJECTS),
        )

    def test_preserves_initial_policy_rules(self) -> None:
        initial_narrow = rule(
            "existing:narrow",
            (
                ("department", frozenset({"A"})),
                ("team", frozenset({"x"})),
            ),
            source="existing",
        )
        accepted_broad = rule(
            "accepted:broad",
            (("department", frozenset({"A"})),),
        )
        current = [initial_narrow, accepted_broad]

        result = compact_semantically_subsumed(current, USERS, OBJECTS)

        self.assertEqual((), result.removed)
        self.assertEqual([initial_narrow, accepted_broad], current)

    def test_prefers_existing_rule_for_equivalent_semantics(self) -> None:
        initial = rule(
            "existing:rule",
            (("department", frozenset({"A"})),),
            source="existing",
        )
        accepted = rule(
            "accepted:rule",
            (("department", frozenset({"A"})),),
        )
        current = [accepted, initial]

        result = compact_semantically_subsumed(current, USERS, OBJECTS)

        self.assertEqual((accepted,), result.removed)
        self.assertEqual([initial], current)


if __name__ == "__main__":
    unittest.main()
