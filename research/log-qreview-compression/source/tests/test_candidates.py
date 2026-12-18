from __future__ import annotations

import unittest

from src.biclique import Biclique
from src.incremental.candidates import generate_candidates
from src.incremental.demand_graph import DemandGraphStore
from src.incremental.models import AuthorizationDecisionRecord, AuthorizationRequest, Decision
from src.incremental.review import oracle_review


def record(request_id: str, subject: str, obj: str) -> AuthorizationDecisionRecord:
    return AuthorizationDecisionRecord(
        request=AuthorizationRequest(
            request_id=request_id,
            batch_id=1,
            timestamp=1,
            subject_id=subject,
            object_id=obj,
            action="read",
            subject_attributes={"uid": subject, "department": "CS"},
            object_attributes={"rid": obj, "type": "dataset"},
        ),
        decision=Decision.DENY,
        policy_version=0,
    )


class CandidateTests(unittest.TestCase):
    def test_candidate_generation_and_oracle_approval(self) -> None:
        users = {
            "u1": {"uid": "u1", "department": "CS"},
            "u2": {"uid": "u2", "department": "CS"},
        }
        objects = {
            "o1": {"rid": "o1", "type": "dataset"},
            "o2": {"rid": "o2", "type": "dataset"},
        }
        records = [
            record("a", "u1", "o1"), record("b", "u1", "o2"),
            record("c", "u2", "o1"), record("d", "u2", "o2"),
        ]
        store = DemandGraphStore()
        store.upsert(records)
        biclique = Biclique(
            frozenset({"u::u1", "u::u2"}),
            frozenset({"r::o1", "r::o2"}),
        )
        candidates = generate_candidates(
            {"read": {biclique}}, store, users, objects, [], records, current_batch=1
        )
        self.assertEqual(1, len(candidates))
        self.assertEqual(
            (("department", frozenset({"CS"})),),
            candidates[0].rule.subject_conditions,
        )
        current_rules = []
        review = oracle_review(
            candidates, current_rules, [candidates[0].rule], users, objects, top_k=1
        )
        self.assertEqual(1, len(review.approved))
        self.assertEqual(1, len(current_rules))

    def test_duplicate_rule_prefers_largest_biclique_deterministically(self) -> None:
        users = {
            "u1": {"uid": "u1", "department": "CS"},
            "u2": {"uid": "u2", "department": "CS"},
        }
        objects = {
            "o1": {"rid": "o1", "type": "dataset"},
            "o2": {"rid": "o2", "type": "dataset"},
        }
        records = [
            record("a", "u1", "o1"), record("b", "u1", "o2"),
            record("c", "u2", "o1"), record("d", "u2", "o2"),
        ]
        store = DemandGraphStore()
        store.upsert(records)
        smaller = Biclique(
            frozenset({"u::u1", "u::u2"}),
            frozenset({"r::o1"}),
        )
        larger = Biclique(
            frozenset({"u::u1", "u::u2"}),
            frozenset({"r::o1", "r::o2"}),
        )

        candidates = generate_candidates(
            {"read": {smaller, larger}},
            store, users, objects, [], records, current_batch=1,
        )

        self.assertEqual(1, len(candidates))
        self.assertEqual(4, candidates[0].support)
        self.assertEqual(frozenset({"o1", "o2"}), candidates[0].source_objects)



if __name__ == "__main__":
    unittest.main()
