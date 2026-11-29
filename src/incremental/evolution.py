"""Synthetic policy-evolution and authorization-decision stream generator."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from pathlib import Path
import random
from typing import TYPE_CHECKING, Iterable, Sequence

from src.abac_parser import parse_abac_file
from .models import (
    AuthorizationDecisionRecord,
    AuthorizationRequest,
    Decision,
    GroundTruthLabel,
)
from .policy import PolicyRule, evaluate_policy, policy_semantics

if TYPE_CHECKING:
    from .policy import SemanticCache


@dataclass(frozen=True)
class PolicyChange:
    batch_id: int
    added_rule: PolicyRule | None = None
    # canonical_key of a rule to remove from the ground-truth policy.
    # Simulates rule revocation (e.g. employee departure, org change).
    removed_rule_key: tuple | None = None

    def __post_init__(self) -> None:
        if self.added_rule is None and self.removed_rule_key is None:
            raise ValueError("PolicyChange must specify added_rule or removed_rule_key")


@dataclass(frozen=True)
class EvolutionConfig:
    total_batches: int = 8
    requests_per_batch: int = 120
    invalid_request_fraction: float = 0.35
    unmet_focus_fraction: float = 0.65
    seed: int = 42
    injection_seed: int | None = None
    # When true, request sampling uses the fixed base policy as its reference,
    # so competing mining methods receive the same permission tape.
    fixed_request_tape: bool = False


class EvolutionScenario:
    """Ground-truth evolution with a separately maintained deployed policy."""

    def __init__(
        self,
        users: dict,
        objects: dict,
        base_rules: Sequence[PolicyRule],
        changes: Sequence[PolicyChange],
        config: EvolutionConfig,
    ) -> None:
        self.users = users
        self.objects = objects
        self.base_rules = list(base_rules)
        self.changes = sorted(changes, key=lambda item: item.batch_id)
        self.config = config
        self.random = random.Random(config.seed)
        self.actions = sorted({
            action
            for rule in [
                *self.base_rules,
                *(c.added_rule for c in self.changes if c.added_rule is not None),
            ]
            for action in rule.actions
        })
        self.universe = list(product(self.users, self.objects, self.actions))

    @staticmethod
    def _diverse_holdout(
        eligible: list[PolicyRule],
        holdout_count: int,
        seed: int,
    ) -> list[PolicyRule]:
        """Select *holdout_count* rules maximising action and complexity diversity.

        Algorithm:
        1. Group eligible rules by their *primary* action (sorted action set → first).
        2. Within each group sort by complexity descending (prefer complex rules
           first — they are harder to recover and thus more informative).
        3. Round-robin across groups, using *seed* to shuffle group order, until
           *holdout_count* rules have been collected.
        """

        from collections import defaultdict

        groups: dict[str, list[PolicyRule]] = defaultdict(list)
        for rule in eligible:
            primary = sorted(rule.actions)[0]
            groups[primary].append(rule)
        for key in groups:
            groups[key].sort(key=lambda r: r.complexity, reverse=True)

        rng = random.Random(seed)
        group_keys = sorted(groups)
        rng.shuffle(group_keys)

        selected: list[PolicyRule] = []
        selected_keys: set[tuple] = set()
        round_idx = 0
        while len(selected) < holdout_count:
            added_this_round = False
            for key in group_keys:
                if len(selected) >= holdout_count:
                    break
                pool = groups[key]
                # Pick the next un-selected rule from this group.
                for rule in pool:
                    if rule.canonical_key not in selected_keys:
                        selected.append(rule)
                        selected_keys.add(rule.canonical_key)
                        added_this_round = True
                        break
            if not added_this_round:
                break  # all groups exhausted
            round_idx += 1
        return selected

    @classmethod
    def from_abac_file(
        cls,
        path: str | Path,
        config: EvolutionConfig | None = None,
        holdout_count: int = 2,
        injection_batches: Sequence[int] | None = None,
        randomize_injection: bool = False,
        allow_constrained_holdout: bool = False,
        holdout_scope: str | None = None,
        holdout_strategy: str = "tail",
        holdout_seed: int | None = None,
        require_nonredundant_holdouts: bool = False,
    ) -> "EvolutionScenario":
        config = config or EvolutionConfig()
        users, objects, parsed_rules = parse_abac_file(path)
        rules = [PolicyRule.from_abac_rule(rule, source="ground_truth") for rule in parsed_rules]

        scope = holdout_scope or (
            "representable" if allow_constrained_holdout else "static"
        )
        if scope not in {"static", "representable", "relational"}:
            raise ValueError(f"unknown holdout scope: {scope}")

        def representable(rule: PolicyRule) -> bool:
            return (
                len(rule.actions) == 1
                and len(rule.constraints) <= 2
                and len(rule.subject_conditions) + len(rule.object_conditions) <= 2
                and all(
                    constraint.op in {"eq", "contains", "elem_of"}
                    for constraint in rule.constraints
                )
            )

        eligible = []
        for rule in rules:
            static_eligible = (
                not rule.constraints
                and bool(rule.subject_conditions)
                and bool(rule.object_conditions)
            )
            relational_eligible = bool(rule.constraints) and representable(rule)
            if (
                (scope == "static" and static_eligible)
                or (scope == "relational" and relational_eligible)
                or (
                    scope == "representable"
                    and (static_eligible or relational_eligible)
                )
            ):
                eligible.append(rule)
        if require_nonredundant_holdouts:
            # Require permissions unique to each rule even with every other
            # original rule present. This guarantees a non-empty delta for
            # every injection order without using labels in the miner.
            covers = {
                rule.canonical_key: policy_semantics([rule], users, objects)
                for rule in rules
            }
            eligible = [
                rule for rule in eligible
                if covers[rule.canonical_key] - set().union(*(
                    cover for key, cover in covers.items()
                    if key != rule.canonical_key
                ))
            ]
        if len(eligible) < holdout_count:
            raise ValueError(
                f"dataset does not contain {holdout_count} {scope} hold-out rules"
            )
        # ``eligible[-0:]`` means "all items" in Python, not an empty slice.
        # Treat zero holdouts explicitly so the same ABAC-Lab policy can be
        # used as a true no-change/negative-control scenario.
        if holdout_strategy == "diverse" and holdout_count:
            effective_seed = holdout_seed if holdout_seed is not None else config.seed + 50_000
            held_out = cls._diverse_holdout(eligible, holdout_count, effective_seed)
        else:
            held_out = eligible[-holdout_count:] if holdout_count else []
        held_out_keys = {rule.canonical_key for rule in held_out}
        base_rules = [rule for rule in rules if rule.canonical_key not in held_out_keys]

        if injection_batches is not None:
            batches = list(map(int, injection_batches))
            if len(batches) != holdout_count:
                raise ValueError("injection_batches length must equal holdout_count")
        elif randomize_injection and holdout_count:
            # Leave at least one post-change batch for detection.
            pool = list(range(2, max(3, config.total_batches - 1)))
            if len(pool) < holdout_count:
                raise ValueError("not enough eligible batches for randomized injection")
            rng = random.Random(
                config.injection_seed if config.injection_seed is not None else config.seed
            )
            batches = sorted(rng.sample(pool, holdout_count))
        else:
            gap = max(1, config.total_batches // (holdout_count + 1))
            batches = [gap * (index + 1) for index in range(holdout_count)]
        changes = [
            PolicyChange(batch_id=batch_id, added_rule=rule)
            for batch_id, rule in zip(batches, held_out)
        ]
        return cls(users, objects, base_rules, changes, config)

    @classmethod
    def from_abac_file_with_deletions(
        cls,
        path: str | Path,
        config: EvolutionConfig | None = None,
        holdout_count: int = 2,
        deletion_count: int = 1,
    ) -> "EvolutionScenario":
        """Like :meth:`from_abac_file` but also schedules *deletion_count* rule
        revocations interleaved with the additions.

        The scenario:
        - Holds out ``holdout_count`` rules as future *additions*.
        - Picks ``deletion_count`` rules from base_rules to be *revoked* mid-run.
        - Interleaves additions and deletions evenly across batches.
        """
        config = config or EvolutionConfig()
        users, objects, parsed_rules = parse_abac_file(path)
        rules = [PolicyRule.from_abac_rule(rule, source="ground_truth") for rule in parsed_rules]

        eligible = [
            rule for rule in rules
            if not rule.constraints and rule.subject_conditions and rule.object_conditions
        ]
        if len(eligible) < holdout_count + deletion_count:
            raise ValueError(
                "Dataset does not contain enough static rules for the requested scenario"
            )
        held_out = eligible[-holdout_count:]
        held_out_keys = {rule.canonical_key for rule in held_out}
        remaining = [rule for rule in rules if rule.canonical_key not in held_out_keys]

        # Rules to delete are picked from the beginning of remaining (oldest rules).
        to_delete = remaining[:deletion_count]
        base_rules = remaining

        total_events = holdout_count + deletion_count
        gap = max(1, config.total_batches // (total_events + 1))
        changes: list[PolicyChange] = []
        for index, rule in enumerate(held_out):
            changes.append(PolicyChange(
                batch_id=gap * (index + 1),
                added_rule=rule,
            ))
        for index, rule in enumerate(to_delete):
            changes.append(PolicyChange(
                batch_id=gap * (holdout_count + index + 1),
                removed_rule_key=rule.canonical_key,
            ))
        changes.sort(key=lambda c: c.batch_id)
        return cls(users, objects, base_rules, changes, config)

    def initial_policy(self) -> list[PolicyRule]:
        return [
            PolicyRule(
                rule_id=f"existing:{rule.rule_id}",
                subject_conditions=rule.subject_conditions,
                object_conditions=rule.object_conditions,
                actions=rule.actions,
                constraints=rule.constraints,
                source="existing",
            )
            for rule in self.base_rules
        ]

    def ground_truth_rules(self, batch_id: int) -> list[PolicyRule]:
        active = list(self.base_rules)
        for change in self.changes:
            if change.batch_id > batch_id:
                break
            if change.added_rule is not None:
                active.append(change.added_rule)
            if change.removed_rule_key is not None:
                active = [
                    rule for rule in active
                    if rule.canonical_key != change.removed_rule_key
                ]
        return active

    def generate_batch(
        self,
        batch_id: int,
        current_rules: Sequence[PolicyRule],
        policy_version: int,
        semantic_cache: "SemanticCache | None" = None,
    ) -> list[AuthorizationDecisionRecord]:
        gt_rules = self.ground_truth_rules(batch_id)
        if semantic_cache is None:
            gt_semantics = policy_semantics(gt_rules, self.users, self.objects)
            current_semantics = policy_semantics(current_rules, self.users, self.objects)
        else:
            gt_semantics = semantic_cache.policy(gt_rules, self.users, self.objects)
            current_semantics = semantic_cache.policy(
                current_rules, self.users, self.objects
            )
        valid_pool = sorted(gt_semantics)
        invalid_pool = sorted(set(self.universe) - gt_semantics)
        if self.config.fixed_request_tape:
            if semantic_cache is None:
                sampling_semantics = policy_semantics(
                    self.base_rules, self.users, self.objects
                )
            else:
                sampling_semantics = semantic_cache.policy(
                    self.base_rules, self.users, self.objects
                )
        else:
            sampling_semantics = current_semantics
        unmet_pool = sorted(gt_semantics - sampling_semantics)
        covered_valid_pool = sorted(gt_semantics & sampling_semantics)

        total = self.config.requests_per_batch
        invalid_count = round(total * self.config.invalid_request_fraction)
        valid_count = total - invalid_count
        focused_count = (
            min(valid_count, round(valid_count * self.config.unmet_focus_fraction))
            if unmet_pool else 0
        )
        ordinary_count = valid_count - focused_count

        permissions: list[tuple[str, str, str]] = []
        permissions.extend(self._sample(unmet_pool, focused_count))
        permissions.extend(self._sample(covered_valid_pool or valid_pool, ordinary_count))
        permissions.extend(self._sample(invalid_pool, invalid_count))
        self.random.shuffle(permissions)

        records: list[AuthorizationDecisionRecord] = []
        for offset, (subject_id, object_id, action) in enumerate(permissions):
            subject_attributes = self.users[subject_id]
            object_attributes = self.objects[object_id]
            decision, matched = evaluate_policy(
                current_rules, subject_attributes, object_attributes, action
            )
            permission = (subject_id, object_id, action)
            if decision is Decision.PERMIT:
                label = (
                    GroundTruthLabel.VALID_PERMIT
                    if permission in gt_semantics
                    else GroundTruthLabel.OVER_PERMIT
                )
            else:
                label = (
                    GroundTruthLabel.UNMET_DEMAND
                    if permission in gt_semantics
                    else GroundTruthLabel.CORRECT_DENY
                )
            request = AuthorizationRequest(
                request_id=f"b{batch_id:03d}-r{offset:05d}",
                batch_id=batch_id,
                timestamp=batch_id * 1_000_000 + offset,
                subject_id=subject_id,
                object_id=object_id,
                action=action,
                subject_attributes=dict(subject_attributes),
                object_attributes=dict(object_attributes),
                context={"source": "synthetic-evolution"},
            )
            records.append(AuthorizationDecisionRecord(
                request=request,
                decision=decision,
                policy_version=policy_version,
                matched_rule_ids=matched,
                ground_truth_label=label,
            ))
        return records

    def _sample(
        self,
        population: Sequence[tuple[str, str, str]],
        count: int,
    ) -> list[tuple[str, str, str]]:
        if count <= 0 or not population:
            return []
        return [self.random.choice(population) for _ in range(count)]


def split_decisions(
    records: Iterable[AuthorizationDecisionRecord],
) -> tuple[list[AuthorizationDecisionRecord], list[AuthorizationDecisionRecord]]:
    permitted: list[AuthorizationDecisionRecord] = []
    denied: list[AuthorizationDecisionRecord] = []
    for record in records:
        (permitted if record.decision is Decision.PERMIT else denied).append(record)
    return permitted, denied
