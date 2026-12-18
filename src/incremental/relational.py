"""Bounded exact and budgeted incremental relational-constraint mining."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
import hashlib
from time import perf_counter
from typing import Any, Iterable, Mapping, Sequence

from src.abac_parser import Constraint

from .models import AuthorizationDecisionRecord, Candidate, Decision
from .policy import (
    InvalidPredicateData,
    PolicyRule,
    TruthValue,
    constraint_truth,
)
from .semantic_index import (
    BitmapSemanticCache,
    Permission,
    PermissionBitmap,
    SemanticIndex,
)


class DuplicateRequestError(ValueError):
    """A request ID was reused for different content."""


class FixedAttributeViolation(ValueError):
    """An event observation contradicts the fixed entity catalog."""


@dataclass(frozen=True, order=True)
class RelationalPredicate:
    u_attr: str
    op: str
    r_attr: str

    @property
    def item(self) -> tuple:
        return "rel", self.u_attr, self.op, self.r_attr

    def as_constraint(self) -> Constraint:
        return Constraint(self.u_attr, self.op, self.r_attr)


@dataclass(frozen=True)
class StaticPredicate:
    side: str
    attribute: str
    value: Any

    @property
    def item(self) -> tuple:
        return "static", self.side, self.attribute, type(self.value).__name__, self.value

    @property
    def sort_key(self) -> tuple:
        return self.side, self.attribute, type(self.value).__name__, repr(self.value)


@dataclass(frozen=True)
class RelationalPattern:
    action: str
    relations: tuple[RelationalPredicate, ...]
    static: tuple[StaticPredicate, ...] = ()

    @property
    def items(self) -> tuple[tuple, ...]:
        return tuple(relation.item for relation in self.relations) + tuple(
            predicate.item for predicate in self.static
        )

    @property
    def canonical_key(self) -> tuple:
        return (
            self.action,
            tuple((item.u_attr, item.op, item.r_attr) for item in self.relations),
            tuple(item.sort_key for item in self.static),
        )

    def to_rule(self) -> PolicyRule:
        subject_conditions = tuple(
            sorted(
                (
                    (predicate.attribute, frozenset({predicate.value}))
                    for predicate in self.static
                    if predicate.side == "subject"
                ),
                key=lambda item: item[0],
            )
        )
        object_conditions = tuple(
            sorted(
                (
                    (predicate.attribute, frozenset({predicate.value}))
                    for predicate in self.static
                    if predicate.side == "object"
                ),
                key=lambda item: item[0],
            )
        )
        provisional = PolicyRule(
            rule_id="relational-candidate",
            subject_conditions=subject_conditions,
            object_conditions=object_conditions,
            actions=frozenset({self.action}),
            constraints=tuple(item.as_constraint() for item in self.relations),
            source="relational_candidate",
        )
        digest = hashlib.sha1(
            repr(provisional.canonical_key).encode("utf-8")
        ).hexdigest()[:12]
        return PolicyRule(
            rule_id=f"relational:{digest}",
            subject_conditions=subject_conditions,
            object_conditions=object_conditions,
            actions=provisional.actions,
            constraints=provisional.constraints,
            source="relational_candidate",
        )


@dataclass(frozen=True)
class RelationalConfig:
    enabled: bool = True
    # Opt-in: discover short static hypotheses alongside relational patterns.
    # Legacy relational-only discovery remains the default.
    include_static_patterns: bool = field(default=False, kw_only=True)
    static_require_both_sides: bool = field(default=True, kw_only=True)
    mode: str = "exact"  # exact | budgeted
    update_strategy: str = "incremental"  # incremental | recompute
    operators: tuple[str, ...] = ("eq", "contains", "elem_of")
    # None preserves attribute-based discovery. A schema-derived allowlist
    # restricts graph experiments without exposing hidden target rules.
    allowed_relations: tuple[tuple[str, str, str], ...] | None = None
    max_constraints: int = 2
    max_static_conditions: int = 2
    min_permission_support: int = 4
    min_batches: int = 2
    min_subjects: int = 2
    min_objects: int = 2
    min_witness_values: int = 2
    excluded_static_subject_attributes: frozenset[str] = frozenset({"uid", "id"})
    excluded_static_object_attributes: frozenset[str] = frozenset({"rid", "id"})
    state_expansion_budget: int = 10_000
    semantics_budget: int = 200
    cache_max_bytes: int = 256 * 1024 * 1024

    def __post_init__(self) -> None:
        if self.mode not in {"exact", "budgeted"}:
            raise ValueError(f"unknown relational mode: {self.mode}")
        if self.update_strategy not in {"incremental", "recompute"}:
            raise ValueError(
                f"unknown relational update strategy: {self.update_strategy}"
            )
        if self.mode == "budgeted" and self.update_strategy != "incremental":
            raise ValueError("budgeted mode supports only incremental updates")
        if not 1 <= self.max_constraints <= 2:
            raise ValueError("v1 supports one or two relational constraints")
        if not 0 <= self.max_static_conditions <= 2:
            raise ValueError("v1 supports at most two static conditions")
        unsupported = set(self.operators) - {"eq", "contains", "elem_of", "superset"}
        if unsupported:
            raise ValueError(f"unsupported relational operators: {sorted(unsupported)}")


@dataclass
class EvidenceSummary:
    event_ids: frozenset[int]
    permissions: frozenset[Permission]
    request_count: int
    batches: frozenset[int]
    subjects: frozenset[str]
    objects: frozenset[str]
    witnesses: dict[RelationalPredicate, frozenset[Any]]

    @property
    def support(self) -> int:
        return len(self.permissions)


@dataclass
class RelationalState:
    pattern: RelationalPattern
    evidence: EvidenceSummary
    semantics: PermissionBitmap | None = None
    new_permissions: PermissionBitmap | None = None
    active: bool = False


@dataclass(frozen=True)
class RelationalDiagnostics:
    history_events: int
    stored_candidates: int
    active_candidates: int
    state_expansions: int
    semantics_evaluated: int
    safe_pruned: int
    backlog: int
    truncated: bool
    invalid_predicates: int
    inconsistent_attributes: tuple[str, ...]
    cache: dict[str, int | float]
    update_seconds: float
    policy_update_seconds: float


@dataclass(frozen=True)
class AttributePairStats:
    permission_support: int
    request_count: int
    batches: int
    subjects: int
    objects: int
    witnesses: int


@dataclass(frozen=True)
class _EvidenceEvent:
    event_id: int
    record: AuthorizationDecisionRecord
    relation_items: frozenset[RelationalPredicate]
    static_items: frozenset[StaticPredicate]
    witnesses: Mapping[RelationalPredicate, Any]


def _is_collection(value: Any) -> bool:
    return isinstance(value, (set, frozenset, list, tuple))


def _normalized_observation(value: Any) -> Any:
    if _is_collection(value):
        return frozenset(value)
    return value


class RelationalMiner:
    """Incremental miner over immutable historical Deny observations.

    Candidate discovery is delta-complete: after inserting a batch, only
    patterns supported by at least one new event are revisited. A pattern that
    crosses any monotone threshold must have such a new supporting event.
    """

    def __init__(
        self,
        users: Mapping[str, Mapping[str, Any]],
        objects: Mapping[str, Mapping[str, Any]],
        config: RelationalConfig | None = None,
        *,
        entity_version: int = 0,
    ) -> None:
        self.users = users
        self.objects = objects
        self.config = config or RelationalConfig()
        self.semantic_index = SemanticIndex(users, objects, entity_version)
        self.semantic_cache = BitmapSemanticCache(
            self.semantic_index, self.config.cache_max_bytes
        )
        subject_kinds, _ = self._attribute_profiles(users)
        object_kinds, _ = self._attribute_profiles(objects)
        self._static_scalar_attributes = {
            "subject": {
                name for name, kinds in subject_kinds.items() if kinds == {"scalar"}
            },
            "object": {
                name for name, kinds in object_kinds.items() if kinds == {"scalar"}
            },
        }
        self.relation_universe, inconsistent = self._discover_relations()
        self.inconsistent_attributes = tuple(sorted(inconsistent))
        self._events: list[_EvidenceEvent] = []
        self._request_records: dict[str, AuthorizationDecisionRecord] = {}
        self._item_index: dict[tuple, set[int]] = {}
        self._cooccurrence: dict[tuple[str, RelationalPredicate], dict[str, set]] = {}
        self._states: dict[RelationalPattern, RelationalState] = {}
        self.policy_version = -1
        self.policy_semantics = self.semantic_index.empty()
        self._last_policy_update_seconds = 0.0
        self._last_diagnostics = RelationalDiagnostics(
            history_events=0,
            stored_candidates=0,
            active_candidates=0,
            state_expansions=0,
            semantics_evaluated=0,
            safe_pruned=0,
            backlog=0,
            truncated=False,
            invalid_predicates=0,
            inconsistent_attributes=self.inconsistent_attributes,
            cache=self.semantic_cache.info(),
            update_seconds=0.0,
            policy_update_seconds=0.0,
        )

    @property
    def diagnostics(self) -> RelationalDiagnostics:
        return self._last_diagnostics

    @property
    def states(self) -> Mapping[RelationalPattern, RelationalState]:
        return self._states

    def attribute_pair_cooccurrence(
        self,
    ) -> dict[tuple[str, str, str, str], AttributePairStats]:
        """Return the incremental attribute-pair co-occurrence table."""

        result = {}
        for (action, relation), raw in self._cooccurrence.items():
            permissions = raw["permissions"]
            result[(action, relation.u_attr, relation.op, relation.r_attr)] = (
                AttributePairStats(
                    permission_support=len(permissions),
                    request_count=len(raw["requests"]),
                    batches=len(raw["batches"]),
                    subjects=len({permission[0] for permission in permissions}),
                    objects=len({permission[1] for permission in permissions}),
                    witnesses=len(raw["witnesses"]),
                )
            )
        return result

    def _attribute_profiles(self, entities: Mapping[str, Mapping[str, Any]]):
        kinds: dict[str, set[str]] = {}
        domains: dict[str, set[Any]] = {}
        for attributes in entities.values():
            for raw_name, value in attributes.items():
                name = str(raw_name)
                if value is None:
                    continue
                kind = "collection" if _is_collection(value) else "scalar"
                kinds.setdefault(name, set()).add(kind)
                target = domains.setdefault(name, set())
                values = value if _is_collection(value) else (value,)
                for item in values:
                    try:
                        target.add((type(item), item))
                    except TypeError:
                        continue
        return kinds, domains

    def _discover_relations(self) -> tuple[tuple[RelationalPredicate, ...], set[str]]:
        subject_kinds, subject_domains = self._attribute_profiles(self.users)
        object_kinds, object_domains = self._attribute_profiles(self.objects)
        inconsistent = {
            f"subject.{name}" for name, kinds in subject_kinds.items() if len(kinds) > 1
        } | {
            f"object.{name}" for name, kinds in object_kinds.items() if len(kinds) > 1
        }
        relations: list[RelationalPredicate] = []
        for u_attr in sorted(subject_kinds):
            if len(subject_kinds[u_attr]) != 1:
                continue
            for r_attr in sorted(object_kinds):
                if len(object_kinds[r_attr]) != 1:
                    continue
                if (not (subject_domains.get(u_attr, set()) & object_domains.get(r_attr, set()))
                        and "superset" not in self.config.operators):
                    continue
                u_kind = next(iter(subject_kinds[u_attr]))
                r_kind = next(iter(object_kinds[r_attr]))
                if "eq" in self.config.operators and u_kind == r_kind == "scalar":
                    relations.append(RelationalPredicate(u_attr, "eq", r_attr))
                if (
                    "contains" in self.config.operators
                    and u_kind == "collection"
                    and r_kind == "scalar"
                ):
                    relations.append(RelationalPredicate(u_attr, "contains", r_attr))
                if (
                    "elem_of" in self.config.operators
                    and u_kind == "scalar"
                    and r_kind == "collection"
                ):
                    relations.append(RelationalPredicate(u_attr, "elem_of", r_attr))
                if "superset" in self.config.operators and u_kind == r_kind == "collection":
                    relations.append(RelationalPredicate(u_attr, "superset", r_attr))
        if self.config.allowed_relations is not None:
            allowed = {tuple(item) for item in self.config.allowed_relations}
            relations = [r for r in relations if (r.u_attr, r.op, r.r_attr) in allowed]
        return tuple(sorted(relations)), inconsistent

    def _validate_observation(
        self, entity_id: str, observed: Mapping[str, Any], catalog: Mapping[str, Mapping], side: str
    ) -> None:
        if entity_id not in catalog:
            raise FixedAttributeViolation(f"unknown {side} entity: {entity_id}")
        expected = catalog[entity_id]
        for attribute, value in observed.items():
            if value is None:
                continue
            if attribute not in expected:
                raise FixedAttributeViolation(
                    f"{side} {entity_id!r} observes catalog-missing attribute {attribute!r}"
                )
            if _normalized_observation(value) != _normalized_observation(expected[attribute]):
                raise FixedAttributeViolation(
                    f"{side} {entity_id!r} attribute {attribute!r} conflicts with catalog"
                )

    @staticmethod
    def _witness(
        relation: RelationalPredicate,
        subject_attributes: Mapping[str, Any],
        object_attributes: Mapping[str, Any],
    ) -> Any:
        if relation.op in {"eq", "elem_of"}:
            return subject_attributes[relation.u_attr]
        if relation.op == "superset":
            return frozenset(object_attributes[relation.r_attr])
        return object_attributes[relation.r_attr]

    def _event_from_record(
        self, record: AuthorizationDecisionRecord
    ) -> tuple[_EvidenceEvent, int]:
        request = record.request
        self._validate_observation(
            request.subject_id, request.subject_attributes, self.users, "subject"
        )
        self._validate_observation(
            request.object_id, request.object_attributes, self.objects, "object"
        )
        relation_items: set[RelationalPredicate] = set()
        witnesses: dict[RelationalPredicate, Any] = {}
        invalid_count = 0
        for relation in self.relation_universe:
            try:
                truth = constraint_truth(
                    relation.as_constraint(),
                    request.subject_attributes,
                    request.object_attributes,
                )
            except InvalidPredicateData:
                invalid_count += 1
                continue
            if truth is TruthValue.TRUE:
                relation_items.add(relation)
                witnesses[relation] = self._witness(
                    relation,
                    request.subject_attributes,
                    request.object_attributes,
                )

        static_items: set[StaticPredicate] = set()
        for side, attributes, excluded in (
            (
                "subject",
                request.subject_attributes,
                self.config.excluded_static_subject_attributes,
            ),
            (
                "object",
                request.object_attributes,
                self.config.excluded_static_object_attributes,
            ),
        ):
            for raw_attribute, value in attributes.items():
                attribute = str(raw_attribute)
                if (
                    attribute.lower() in excluded
                    or attribute not in self._static_scalar_attributes[side]
                    or value is None
                    or _is_collection(value)
                ):
                    continue
                try:
                    hash(value)
                except TypeError:
                    continue
                static_items.add(StaticPredicate(side, attribute, value))
        return (
            _EvidenceEvent(
                event_id=len(self._events),
                record=record,
                relation_items=frozenset(relation_items),
                static_items=frozenset(static_items),
                witnesses=witnesses,
            ),
            invalid_count,
        )

    def _insert_records(
        self, records: Iterable[AuthorizationDecisionRecord]
    ) -> tuple[list[_EvidenceEvent], int]:
        inserted: list[_EvidenceEvent] = []
        invalid_count = 0
        for record in records:
            if record.decision is not Decision.DENY:
                continue
            request_id = record.request.request_id
            previous = self._request_records.get(request_id)
            if previous is not None:
                if (
                    previous.request != record.request
                    or previous.decision is not record.decision
                    or previous.policy_version != record.policy_version
                    or previous.matched_rule_ids != record.matched_rule_ids
                ):
                    raise DuplicateRequestError(
                        f"request_id {request_id!r} has conflicting content"
                    )
                continue
            event, invalid = self._event_from_record(record)
            self._request_records[request_id] = record
            self._events.append(event)
            inserted.append(event)
            invalid_count += invalid
            for relation in event.relation_items:
                table = self._cooccurrence.setdefault(
                    (record.request.action, relation),
                    {
                        "permissions": set(),
                        "requests": set(),
                        "batches": set(),
                        "witnesses": set(),
                    },
                )
                table["permissions"].add(record.request.permission)
                table["requests"].add(record.request.request_id)
                table["batches"].add(record.request.batch_id)
                witness = event.witnesses[relation]
                try:
                    table["witnesses"].add((type(witness), witness))
                except TypeError:
                    table["witnesses"].add((type(witness), repr(witness)))
            for item in (
                [relation.item for relation in event.relation_items]
                + [predicate.item for predicate in event.static_items]
            ):
                self._item_index.setdefault(item, set()).add(event.event_id)
        return inserted, invalid_count

    def _patterns_for_event(self, event: _EvidenceEvent):
        relations = sorted(
            event.relation_items,
            key=lambda item: (-len(self._item_index.get(item.item, ())), item),
        )
        static = sorted(
            event.static_items,
            key=lambda item: (
                -len(self._item_index.get(item.item, ())),
                item.sort_key,
            ),
        )
        max_relations = min(self.config.max_constraints, len(relations))
        max_static = min(self.config.max_static_conditions, len(static))
        # Budgeted traversal prefers fewer predicates, then predicates with
        # higher marginal event support. Canonical sorting keeps keys stable.
        for total_predicates in range(1, max_relations + max_static + 1):
            first_relation = 0 if self.config.include_static_patterns else 1
            for relation_count in range(first_relation, max_relations + 1):
                static_count = total_predicates - relation_count
                if not 0 <= static_count <= max_static:
                    continue
                for relation_group in combinations(relations, relation_count):
                    for static_group in combinations(static, static_count):
                        names = [(item.side, item.attribute) for item in static_group]
                        if len(names) != len(set(names)):
                            continue
                        yield RelationalPattern(
                            action=event.record.request.action,
                            relations=tuple(sorted(relation_group)),
                            static=tuple(
                                sorted(static_group, key=lambda item: item.sort_key)
                            ),
                        )

    def _matching_event_ids(self, pattern: RelationalPattern) -> set[int]:
        item_sets = [self._item_index.get(item, set()) for item in pattern.items]
        if not item_sets:
            return set()
        event_ids = set(min(item_sets, key=len))
        for ids in item_sets:
            event_ids.intersection_update(ids)
        return {
            event_id
            for event_id in event_ids
            if self._events[event_id].record.request.action == pattern.action
        }

    @staticmethod
    def _pruning_parent(pattern: RelationalPattern) -> RelationalPattern | None:
        """Return a conjunctive parent whose threshold failure is monotone."""

        if pattern.static:
            if not pattern.relations and len(pattern.static) == 1:
                return None
            return RelationalPattern(
                pattern.action, pattern.relations, pattern.static[:-1]
            )
        if len(pattern.relations) > 1:
            return RelationalPattern(
                pattern.action, pattern.relations[:-1], ()
            )
        return None

    def _summarize(self, pattern: RelationalPattern) -> EvidenceSummary:
        event_ids = self._matching_event_ids(pattern)
        events = [self._events[event_id] for event_id in sorted(event_ids)]
        witnesses: dict[RelationalPredicate, frozenset[Any]] = {}
        for relation in pattern.relations:
            values = set()
            for event in events:
                value = event.witnesses[relation]
                try:
                    values.add((type(value), value))
                except TypeError:
                    values.add((type(value), repr(value)))
            witnesses[relation] = frozenset(values)
        permissions = frozenset(event.record.request.permission for event in events)
        return EvidenceSummary(
            event_ids=frozenset(event_ids),
            permissions=permissions,
            request_count=len(events),
            batches=frozenset(event.record.request.batch_id for event in events),
            subjects=frozenset(permission[0] for permission in permissions),
            objects=frozenset(permission[1] for permission in permissions),
            witnesses=witnesses,
        )

    def _meets_thresholds(self, evidence: EvidenceSummary) -> bool:
        return (
            evidence.support >= self.config.min_permission_support
            and len(evidence.batches) >= self.config.min_batches
            and len(evidence.subjects) >= self.config.min_subjects
            and len(evidence.objects) >= self.config.min_objects
            and all(
                len(values) >= self.config.min_witness_values
                for values in evidence.witnesses.values()
            )
        )

    def apply_policy_transaction(
        self, rules: Sequence[PolicyRule], policy_version: int
    ) -> list[Candidate]:
        if policy_version <= self.policy_version:
            raise ValueError(
                f"policy_version must increase ({policy_version} <= {self.policy_version})"
            )
        started = perf_counter()
        self.policy_version = policy_version
        self.policy_semantics = self.semantic_cache.policy(rules, policy_version)
        result = self._evaluate_states()
        self._last_policy_update_seconds = perf_counter() - started
        self._last_diagnostics = RelationalDiagnostics(
            **{
                **self._last_diagnostics.__dict__,
                "policy_update_seconds": self._last_policy_update_seconds,
            }
        )
        return result

    def update_batch(
        self,
        records: Iterable[AuthorizationDecisionRecord],
        *,
        current_rules: Sequence[PolicyRule],
        policy_version: int,
    ) -> list[Candidate]:
        update_started = perf_counter()
        if policy_version != self.policy_version:
            if policy_version < self.policy_version:
                raise ValueError("policy version moved backwards")
            self.apply_policy_transaction(current_rules, policy_version)
        inserted, invalid_count = self._insert_records(records)
        expansions = 0
        safe_pruned = 0
        truncated = False
        seen_patterns: set[RelationalPattern] = set()

        # Higher-support predicates are visited first in budgeted mode.
        inserted.sort(
            key=lambda event: (
                -max(
                    (
                        len(self._item_index.get(relation.item, ()))
                        for relation in event.relation_items
                    ),
                    default=0,
                ),
                event.record.request.permission,
                event.record.request.request_id,
            )
        )
        for event in (inserted if self.config.update_strategy != "recompute" else []):
            for pattern in self._patterns_for_event(event):
                if pattern in seen_patterns:
                    continue
                seen_patterns.add(pattern)
                parent = self._pruning_parent(pattern)
                if parent is not None and parent not in self._states:
                    # All mandatory thresholds (permission, batch, entity and
                    # existing-witness diversity) are anti-monotone under
                    # conjunction at this evidence snapshot.
                    safe_pruned += 1
                    continue
                if (
                    self.config.mode == "budgeted"
                    and expansions >= self.config.state_expansion_budget
                ):
                    truncated = True
                    break
                expansions += 1
                evidence = self._summarize(pattern)
                existing = self._states.get(pattern)
                if existing is not None:
                    existing.evidence = evidence
                elif self._meets_thresholds(evidence):
                    self._states[pattern] = RelationalState(pattern, evidence)
            if truncated:
                break

        if self.config.update_strategy == "recompute":
            # Verification baseline: discard the delta-maintained candidate
            # table and rebuild it from the complete history snapshot.
            self._states = self.recompute_exact(materialize=False)

        candidates = self._evaluate_states()
        previous = self._last_diagnostics
        self._last_diagnostics = RelationalDiagnostics(
            history_events=len(self._events),
            stored_candidates=len(self._states),
            active_candidates=len(candidates),
            state_expansions=expansions,
            semantics_evaluated=self._last_diagnostics.semantics_evaluated,
            safe_pruned=safe_pruned,
            backlog=self._last_diagnostics.backlog,
            truncated=truncated or self._last_diagnostics.truncated,
            invalid_predicates=previous.invalid_predicates + invalid_count,
            inconsistent_attributes=self.inconsistent_attributes,
            cache=self.semantic_cache.info(),
            update_seconds=perf_counter() - update_started,
            policy_update_seconds=self._last_policy_update_seconds,
        )
        return candidates

    def recompute_exact(self, *, materialize: bool = True) -> dict[RelationalPattern, RelationalState]:
        """Independent full-history candidate enumeration for verification."""

        patterns: set[RelationalPattern] = set()
        for event in self._events:
            patterns.update(self._patterns_for_event(event))
        recomputed: dict[RelationalPattern, RelationalState] = {}
        for pattern in patterns:
            evidence = self._summarize(pattern)
            if self._meets_thresholds(evidence):
                if not materialize:
                    recomputed[pattern] = RelationalState(pattern, evidence)
                    continue
                rule = pattern.to_rule()
                semantics = self.semantic_cache.rule(rule)
                new_permissions = semantics - self.policy_semantics
                active = bool(new_permissions) and bool(
                    set(evidence.permissions) & set(new_permissions)
                )
                recomputed[pattern] = RelationalState(
                    pattern, evidence, semantics, new_permissions, active
                )
        return recomputed

    def _evaluate_states(self) -> list[Candidate]:
        ordered = sorted(
            (state for state in self._states.values()
             if state.pattern.relations or not self.config.static_require_both_sides
             or {p.side for p in state.pattern.static} == {"subject", "object"}),
            key=lambda state: (
                -state.evidence.support,
                -len(state.evidence.batches),
                len(state.pattern.relations) + len(state.pattern.static),
                repr(state.pattern.canonical_key),
            ),
        )
        limit = (
            self.config.semantics_budget
            if self.config.mode == "budgeted"
            else len(ordered)
        )
        evaluated = 0
        active: list[Candidate] = []
        active_demand = {
            event.record.request.permission
            for event in self._events
            if event.record.request.permission not in self.policy_semantics
        }
        for state in ordered[:limit]:
            rule = state.pattern.to_rule()
            state.semantics = self.semantic_cache.rule(rule)
            state.new_permissions = state.semantics - self.policy_semantics
            evidence_demand = set(state.evidence.permissions) & active_demand
            covered_demand = set(state.new_permissions) & evidence_demand
            state.active = bool(state.new_permissions) and bool(covered_demand)
            evaluated += 1
            if not state.active:
                continue
            first_batch = min(state.evidence.batches)
            last_batch = max(event.record.request.batch_id for event in self._events)
            lifetime = max(1, last_batch - first_batch + 1)
            reliability = len(set(state.new_permissions) & set(state.evidence.permissions)) / len(
                state.new_permissions
            )
            active.append(Candidate(
                candidate_id=rule.rule_id,
                rule=rule,
                source_users=state.evidence.subjects,
                source_objects=state.evidence.objects,
                source="relational" if state.pattern.relations else "static_pattern",
                support=state.evidence.support,
                request_count=state.evidence.request_count,
                batches_seen=len(state.evidence.batches),
                demand_coverage=len(covered_demand) / max(1, len(active_demand)),
                stability=min(1.0, len(state.evidence.batches) / lifetime),
                diversity=min(
                    1.0,
                    (len(state.evidence.subjects) * len(state.evidence.objects)) ** 0.5 / 5.0,
                ),
                expansion_risk=1.0 - reliability,
                complexity=min(1.0, rule.complexity / 10.0),
                reliability=reliability,
                wsc=float(rule.complexity),
                new_allow_count=len(state.new_permissions),
                active=True,
                witness_counts={
                    f"{relation.u_attr}:{relation.op}:{relation.r_attr}": len(values)
                    for relation, values in state.evidence.witnesses.items()
                },
            ))
        backlog = max(0, len(ordered) - limit)
        self._last_diagnostics = RelationalDiagnostics(
            history_events=len(self._events),
            stored_candidates=len(self._states),
            active_candidates=len(active),
            state_expansions=self._last_diagnostics.state_expansions,
            semantics_evaluated=evaluated,
            safe_pruned=self._last_diagnostics.safe_pruned,
            backlog=backlog,
            truncated=(self.config.mode == "budgeted" and backlog > 0),
            invalid_predicates=self._last_diagnostics.invalid_predicates,
            inconsistent_attributes=self.inconsistent_attributes,
            cache=self.semantic_cache.info(),
            update_seconds=self._last_diagnostics.update_seconds,
            policy_update_seconds=self._last_policy_update_seconds,
        )
        return active

    def state_signature(self, *, recompute: bool = False) -> dict[tuple, tuple]:
        states = self.recompute_exact() if recompute else self._states
        signature = {}
        for pattern, state in states.items():
            semantics = state.semantics or self.semantic_cache.rule(pattern.to_rule())
            new_permissions = state.new_permissions
            if new_permissions is None:
                new_permissions = semantics - self.policy_semantics
            active = bool(new_permissions) and bool(
                set(state.evidence.permissions) & set(new_permissions)
            )
            signature[pattern.canonical_key] = (
                state.evidence.event_ids,
                state.evidence.permissions,
                frozenset(semantics),
                frozenset(new_permissions),
                active,
            )
        return signature
