from __future__ import annotations

import unittest

from src.incremental.metrics import HeldoutRecoveryTracker
from src.incremental.policy import PolicyRule


def rule(rule_id: str, role: str) -> PolicyRule:
    return PolicyRule(
        rule_id=rule_id,
        subject_conditions=(("role", frozenset({role})),),
        object_conditions=(("type", frozenset({"doc"})),),
        actions=frozenset({"read"}),
    )


class HeldoutRecoveryTrackerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.users = {
            "u1": {"role": "staff"},
            "u2": {"role": "student"},
        }
        self.objects = {"o1": {"type": "doc"}}

    def test_recovery_latency_starts_at_injection_batch(self) -> None:
        tracker = HeldoutRecoveryTracker(((2, frozenset({("u2", "o1", "read")})),))
        before = tracker.snapshot(1, [rule("staff", "staff")], self.users, self.objects)
        self.assertIsNone(before.heldout_recovery_rate)

        active = tracker.snapshot(2, [rule("staff", "staff")], self.users, self.objects)
        self.assertEqual(0.0, active.heldout_recovery_rate)
        self.assertEqual(1, active.censored_heldout_count)

        recovered = tracker.snapshot(
            3,
            [rule("staff", "staff"), rule("student", "student")],
            self.users,
            self.objects,
        )
        self.assertEqual(1.0, recovered.heldout_recovery_rate)
        self.assertEqual(1.0, recovered.recovery_latency_batches)
        self.assertEqual(1, recovered.recovered_this_batch)

        stable = tracker.snapshot(
            4,
            [rule("staff", "staff"), rule("student", "student")],
            self.users,
            self.objects,
        )
        self.assertEqual(0, stable.recovered_this_batch)
        self.assertEqual(1.0, stable.recovery_latency_batches)


if __name__ == "__main__":
    unittest.main()
