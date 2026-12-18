from __future__ import annotations

import unittest

from src.biclique import Biclique
from src.incremental.candidates import generate_candidates, pareto_preserving_order
from src.incremental.models import Candidate
from src.incremental.policy import PolicyRule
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
    def test_pareto_order_preserves_non_dominated_tradeoff(self) -> None:
        def candidate(name, coverage, reliability, support, wsc, score):
            return Candidate(
                candidate_id=name,
                rule=PolicyRule(
                    rule_id=name,
                    subject_conditions=(),
                    object_conditions=(),
                    actions=frozenset({"read"}),
                ),
                source_users=frozenset(),
                source_objects=frozenset(),
                demand_coverage=coverage,
                reliability=reliability,
                support=support,
                stability=1.0,
                diversity=1.0,
                wsc=wsc,
                score=score,
            )

        broad = candidate("broad", 0.8, 0.9, 8, 3.0, 0.2)
        precise = candidate("precise", 0.5, 1.0, 5, 2.0, 0.3)
        dominated = candidate("dominated", 0.4, 0.8, 4, 4.0, 0.9)

        ordered = pareto_preserving_order([dominated, precise, broad])

        self.assertEqual(["precise", "broad", "dominated"], [c.candidate_id for c in ordered])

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
        store.upsert([*records, record("retry", "u1", "o1")])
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
        self.assertEqual(5, candidates[0].request_count)
        self.assertEqual(frozenset({"o1", "o2"}), candidates[0].source_objects)



if __name__ == "__main__":
    unittest.main()
