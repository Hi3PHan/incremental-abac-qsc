"""Saved exogenous request tapes for paired static-manuscript experiments.

Sampling always uses P0, never a learned policy. A tape is generated once in
reference batches then re-partitioned; changes retain their request offsets.
For a change inside a replay batch the oracle sees it at batch close, while
each event retains its ground-truth permission at its original event time.
"""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path

from .evolution import EvolutionScenario, PolicyChange
from .models import AuthorizationDecisionRecord, AuthorizationRequest, Decision, GroundTruthLabel
from .policy import SemanticCache, evaluate_policy


def tape_hash(tape: list[dict]) -> str:
    return hashlib.sha256(json.dumps(tape, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def build_tape(scenario: EvolutionScenario, total_requests: int | None = None) -> list[dict]:
    total = total_requests if total_requests is not None else (
        scenario.config.total_batches * scenario.config.requests_per_batch
    )
    if total <= 0 or total > scenario.config.total_batches * scenario.config.requests_per_batch:
        raise ValueError("total_requests must fit in the reference scenario")
    cache = SemanticCache()
    tape = []
    # Reset the generator so repeated construction is deterministic.
    scenario.random.seed(scenario.config.seed)
    for batch in range(scenario.config.total_batches):
        for record in scenario.generate_batch(batch, scenario.initial_policy(), 0, cache):
            tape.append({
                "index": len(tape),
                "subject": record.request.subject_id,
                "object": record.request.object_id,
                "action": record.request.action,
                "truth_permit": record.ground_truth_label in {
                    GroundTruthLabel.VALID_PERMIT, GroundTruthLabel.UNMET_DEMAND,
                },
            })
            if len(tape) == total:
                return tape
    raise ValueError("generator produced fewer requests than requested")


class ReplayScenario(EvolutionScenario):
    def __init__(self, reference: EvolutionScenario, tape: list[dict], batch_size: int):
        if not tape or batch_size <= 0:
            raise ValueError("nonempty tape and positive batch_size required")
        self.users, self.objects = reference.users, reference.objects
        self.base_rules = list(reference.base_rules)
        self.config = replace(reference.config, total_batches=math.ceil(len(tape) / batch_size), requests_per_batch=batch_size)
        self.actions = reference.actions
        self.changes = [PolicyChange(
            batch_id=c.batch_id * reference.config.requests_per_batch // batch_size,
            added_rule=c.added_rule, removed_rule_key=c.removed_rule_key,
        ) for c in reference.changes]
        self.tape = tape
        self.request_hash = tape_hash(tape)

    def generate_batch(self, batch_id, current_rules, policy_version, semantic_cache=None):
        start = batch_id * self.config.requests_per_batch
        return self._records(self.tape[start:start + self.config.requests_per_batch],
                             batch_id, current_rules, policy_version)

    def _records(self, items, batch_id, current_rules, policy_version):
        records = []
        for item in items:
            subject, obj, action = item["subject"], item["object"], item["action"]
            decision, matched = evaluate_policy(current_rules, self.users[subject], self.objects[obj], action)
            label = (
                GroundTruthLabel.VALID_PERMIT if item["truth_permit"] else GroundTruthLabel.OVER_PERMIT
            ) if decision is Decision.PERMIT else (
                GroundTruthLabel.UNMET_DEMAND if item["truth_permit"] else GroundTruthLabel.CORRECT_DENY
            )
            records.append(AuthorizationDecisionRecord(
                request=AuthorizationRequest(
                    request_id=f"tape-{item['index']:08d}", batch_id=batch_id,
                    timestamp=item["index"], subject_id=subject, object_id=obj, action=action,
                    subject_attributes=dict(self.users[subject]), object_attributes=dict(self.objects[obj]),
                    context={"source": "fixed-request-tape"},
                ), decision=decision, policy_version=policy_version,
                matched_rule_ids=matched, ground_truth_label=label,
            ))
        return records

    def save_tape(self, path: str | Path):
        Path(path).write_text(json.dumps(self.tape, indent=2), encoding="utf-8")
