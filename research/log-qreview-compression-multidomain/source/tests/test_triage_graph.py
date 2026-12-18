from __future__ import annotations

import unittest

from src.incremental.demand_graph import DemandGraphStore
from src.incremental.local_biclique import LocalBicliqueMaintainer
from src.incremental.models import (
    AuthorizationDecisionRecord,
    AuthorizationRequest,
    Decision,
)
from src.incremental.triage import DeniedDecisionTriage, TriageConfig


def denied_record(
    request_id: str,
    batch: int,
    subject: str,
    obj: str,
) -> AuthorizationDecisionRecord:
    return AuthorizationDecisionRecord(
        request=AuthorizationRequest(
            request_id=request_id,
            batch_id=batch,
            timestamp=batch * 100 + len(request_id),
            subject_id=subject,
            object_id=obj,
            action="read",
            subject_attributes={"uid": subject, "department": "CS"},
            object_attributes={"rid": obj, "type": "dataset"},
        ),
        decision=Decision.DENY,
        policy_version=0,
    )


class TriageAndGraphTests(unittest.TestCase):
    def test_triage_promotes_stable_diverse_pattern(self) -> None:
        triage = DeniedDecisionTriage(TriageConfig(
            min_support=4,
            min_batches=2,
            min_subjects=2,
            min_objects=2,
        ))
        first = triage.process([
            denied_record("a", 0, "u1", "o1"),
            denied_record("b", 0, "u2", "o2"),
        ])
        self.assertFalse(first.promoted)
        second = triage.process([
            denied_record("c", 1, "u1", "o2"),
            denied_record("d", 1, "u2", "o1"),
        ])
        self.assertEqual(4, len(second.promoted))

    def test_local_bicliques_match_global_after_insertions(self) -> None:
        store = DemandGraphStore()
        maintainer = LocalBicliqueMaintainer(min_support=1)
        records = [
            denied_record("a", 0, "u1", "o1"),
            denied_record("b", 0, "u1", "o2"),
            denied_record("c", 1, "u2", "o1"),
            denied_record("d", 1, "u2", "o2"),
        ]
        for record in records:
            updates = store.upsert([record])
            maintainer.update(store.graphs, updates)
            global_index, _ = maintainer.global_recompute(store.graphs)
            self.assertEqual(global_index["read"], maintainer.index["read"])


if __name__ == "__main__":
    unittest.main()
