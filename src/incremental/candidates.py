"""Generate and rank ABAC policy-change candidates from demand bicliques."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Iterable, Mapping, Sequence

from src.biclique import Biclique
from .demand_graph import DemandGraphStore
from .models import AuthorizationDecisionRecord, Candidate
from .policy import PolicyRule, SemanticCache, policy_semantics, rule_semantics
from .weighting import WeightCalibrator, weighted_scores


@dataclass(frozen=True)
class CandidateConfig:
    scoring_mode: str = "legacy"  # legacy | entropy | hybrid
    entropy_lambda: float = 0.5
    excluded_subject_attributes: frozenset[str] = frozenset({"uid", "id"})
    excluded_object_attributes: frozenset[str] = frozenset({"rid", "id"})
    require_both_sides: bool = True
    # Ranking weights — adjust to reflect operational priorities.
    # Positive weights reward a trait; negative weights penalise it.
    w_demand_coverage: float = 0.35
    w_stability:       float = 0.25
    w_diversity:       float = 0.15
    w_support:         float = 0.10
    w_expansion_risk:  float = -0.15   # increased penalty vs. original -0.10
    w_complexity:      float = -0.05
    # Condition extraction mode:
    #   "intersection" — original behaviour: keep only attribute values shared
    #                    by *all* entities in the biclique (conservative).
    #   "dominant"     — keep values held by ≥ dominant_threshold fraction of
    #                    entities (improves candidate recall for diverse groups).
    condition_mode: str = "intersection"
    dominant_threshold: float = 0.8
    weight_lambda: float = 0.5
    warmup_batches: int = 3
    recalibration_interval: int = 0
    ahp_consistency_threshold: float = 0.1
    ahp_on_inconsistent: str = "raise"
    ahp_pairwise_matrix: tuple[tuple[float, ...], ...] = (
        (1.0, 7.0 / 3.0, 3.5, 1.4, 7.0 / 3.0),
        (3.0 / 7.0, 1.0, 1.5, 0.6, 1.0),
        (2.0 / 7.0, 2.0 / 3.0, 1.0, 0.4, 2.0 / 3.0),
        (5.0 / 7.0, 5.0 / 3.0, 2.5, 1.0, 5.0 / 3.0),
        (3.0 / 7.0, 1.0, 1.5, 0.6, 1.0),
    )


def _shared_conditions(
    entity_ids: Iterable[str],
    attribute_map: Mapping[str, Mapping],
    excluded: frozenset[str],
    mode: str = "intersection",
    dominant_threshold: float = 0.8,
) -> tuple[tuple[str, frozenset[str]], ...]:
    """Extract shared attribute conditions from a set of entities.

    Parameters
    ----------
    mode:
        ``"intersection"`` — only values present in *every* entity are kept
        (original behaviour, conservative / high precision).

        ``"dominant"`` — values held by at least *dominant_threshold* fraction
        of entities are kept (higher recall for diverse groups).
    """
    ids = list(entity_ids)
    if not ids:
        return ()

    if mode == "dominant":
        # Count occurrences of each (attribute, value) pair across all entities.
        from collections import defaultdict
        counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        for entity_id in ids:
            for name, value in attribute_map[entity_id].items():
                name_str = str(name)
                if name_str.lower() in excluded or value is None:
                    continue
                values = (
                    frozenset(str(v) for v in value)
                    if isinstance(value, (set, frozenset))
                    else frozenset({str(value)})
                )
                for v in values:
                    counts[name_str][v] += 1
        min_count = dominant_threshold * len(ids)
        result: dict[str, frozenset[str]] = {}
        for name, value_counts in counts.items():
            dominant_values = frozenset(
                v for v, cnt in value_counts.items() if cnt >= min_count
            )
            if dominant_values:
                result[name] = dominant_values
        return tuple(sorted(result.items()))

    # Original intersection mode
    first = attribute_map[ids[0]]
    result = {}
    for name, value in first.items():
        if str(name).lower() in excluded or value is None:
            continue
        initial = frozenset(str(item) for item in value) if isinstance(value, (set, frozenset)) else frozenset({str(value)})
        result[str(name)] = initial

    for entity_id in ids[1:]:
        attributes = attribute_map[entity_id]
        for name in list(result):
            value = attributes.get(name)
            if value is None:
                del result[name]
                continue
            current = frozenset(str(item) for item in value) if isinstance(value, (set, frozenset)) else frozenset({str(value)})
            shared = result[name] & current
            if shared:
                result[name] = shared
            else:
                del result[name]
    return tuple(sorted(result.items()))


def _candidate_id(rule: PolicyRule) -> str:
    digest = hashlib.sha1(repr(rule.canonical_key).encode("utf-8")).hexdigest()[:12]
    return f"candidate:{digest}"


def _edge_evidence(
    graph_store: DemandGraphStore,
    action: str,
    biclique: Biclique,
) -> tuple[int, int, set[int]]:
    support = 0
    request_count = 0
    batches: set[int] = set()
    graph = graph_store.graph_for(action)
    for subject in biclique.users:
        for obj in biclique.resources:
            if graph.has_edge(subject, obj):
                data = graph[subject][obj]
                # One graph edge is one distinct permission for this action.
                # Retries are retained separately for diagnostics only.
                support += 1
                request_count += int(data.get("count", 0))
                batches.update(data.get("batches", set()))
    return support, request_count, batches

def _biclique_sort_key(biclique: Biclique) -> tuple:
    """Order bicliques deterministically, preferring the largest evidence set."""

    return (
        -(len(biclique.users) * len(biclique.resources)),
        -len(biclique.users),
        -len(biclique.resources),
        tuple(sorted(map(str, biclique.users))),
        tuple(sorted(map(str, biclique.resources))),
    )



def generate_candidates(
    biclique_index: Mapping[str, set[Biclique]],
    graph_store: DemandGraphStore,
    users: Mapping[str, Mapping],
    objects: Mapping[str, Mapping],
    current_rules: Sequence[PolicyRule],
    active_demand_records: Iterable[AuthorizationDecisionRecord],
    current_batch: int,
    config: CandidateConfig | None = None,
    calibrator: WeightCalibrator | None = None,
    semantic_cache: SemanticCache | None = None,
    rank_output: bool = True,
) -> list[Candidate]:
    config = config or CandidateConfig()
    demand_records = list(active_demand_records)
    requested = {record.request.permission for record in demand_records}
    current_semantics = (
        semantic_cache.policy(current_rules, users, objects)
        if semantic_cache is not None
        else policy_semantics(current_rules, users, objects)
    )
    seen_keys: set[tuple] = set()
    candidates: list[Candidate] = []

    for action in sorted(biclique_index):
        for biclique in sorted(biclique_index[action], key=_biclique_sort_key):
            subject_ids = frozenset(graph_store.subject_id(node) for node in biclique.users)
            object_ids = frozenset(graph_store.object_id(node) for node in biclique.resources)
            subject_conditions = _shared_conditions(
                subject_ids, users, config.excluded_subject_attributes,
                mode=config.condition_mode,
                dominant_threshold=config.dominant_threshold,
            )
            object_conditions = _shared_conditions(
                object_ids, objects, config.excluded_object_attributes,
                mode=config.condition_mode,
                dominant_threshold=config.dominant_threshold,
            )
            if not subject_conditions and not object_conditions:
                continue
            if config.require_both_sides and (not subject_conditions or not object_conditions):
                continue

            provisional = PolicyRule(
                rule_id="candidate",
                subject_conditions=subject_conditions,
                object_conditions=object_conditions,
                actions=frozenset({action}),
                source="candidate",
            )
            rule = PolicyRule(
                rule_id=_candidate_id(provisional),
                subject_conditions=provisional.subject_conditions,
                object_conditions=provisional.object_conditions,
                actions=provisional.actions,
                source="candidate",
            )
            if rule.canonical_key in seen_keys:
                continue
            seen_keys.add(rule.canonical_key)

            cover = (
                semantic_cache.rule(rule, users, objects)
                if semantic_cache is not None
                else rule_semantics(rule, users, objects)
            )
            new_allow = cover - current_semantics
            covered_demand = new_allow & requested
            if not new_allow or not covered_demand:
                continue

            support, request_count, batches = _edge_evidence(
                graph_store, action, biclique
            )
            first_batch = min(batches) if batches else current_batch
            lifetime = max(1, current_batch - first_batch + 1)
            expansion_risk = len(new_allow - requested) / len(new_allow)
            kind = "ADD"
            for existing_rule in current_rules:
                existing_cover = (
                    semantic_cache.rule(existing_rule, users, objects)
                    if semantic_cache is not None
                    else rule_semantics(existing_rule, users, objects)
                )
                if existing_cover and existing_cover < cover:
                    kind = "EXPAND"
                    break

            candidates.append(Candidate(
                candidate_id=rule.rule_id,
                rule=rule,
                source_users=subject_ids,
                source_objects=object_ids,
                kind=kind,
                support=support,
                request_count=request_count,
                batches_seen=len(batches),
                demand_coverage=len(covered_demand) / max(1, len(requested)),
                stability=min(1.0, len(batches) / lifetime),
                diversity=min(1.0, (len(subject_ids) * len(object_ids)) ** 0.5 / 5.0),
                expansion_risk=expansion_risk,
                complexity=min(1.0, rule.complexity / 10.0),
                reliability=1.0 - expansion_risk,
                wsc=float(rule.complexity),
                new_allow_count=len(new_allow),
            ))
    if not rank_output:
        return candidates
    return rank_candidates(
        candidates, config, calibrator=calibrator, current_batch=current_batch
    )


def rank_candidates(
    candidates: Sequence[Candidate],
    config: CandidateConfig | None = None,
    calibrator: WeightCalibrator | None = None,
    current_batch: int = 0,
) -> list[Candidate]:
    """Score and sort candidates using configurable weights from *config*.

    Weights are read from :class:`CandidateConfig` so callers can tune
    priorities without touching algorithm code.
    """
    cfg = config or CandidateConfig()
    if not candidates:
        return []
    supported = {
        "legacy", "entropy", "hybrid",
        "ewm", "ahp", "ewm_ahp", "critic_ahp",
    }
    if cfg.scoring_mode not in supported:
        raise ValueError(f"unknown candidate scoring mode: {cfg.scoring_mode}")

    new_modes = {"ewm", "ahp", "ewm_ahp", "critic_ahp"}
    if cfg.scoring_mode in new_modes:
        names = ("coverage", "reliability", "support", "stability", "diversity")
        raw = [
            [
                candidate.demand_coverage,
                candidate.reliability,
                float(candidate.support),
                candidate.stability,
                candidate.diversity,
            ]
            for candidate in candidates
        ]
        active_calibrator = calibrator or WeightCalibrator(
            mode=cfg.scoring_mode,
            pairwise_matrix=cfg.ahp_pairwise_matrix,
            lam=cfg.weight_lambda,
            criterion_types=("benefit",) * len(names),
            warmup_batches=cfg.warmup_batches,
            recalibration_interval=cfg.recalibration_interval,
            consistency_threshold=cfg.ahp_consistency_threshold,
            on_inconsistent=cfg.ahp_on_inconsistent,
        )
        scores, weights, details = active_calibrator.score(raw, current_batch)
        weight_map = dict(zip(names, weights.tolist()))
        for index, (candidate, benefit) in enumerate(zip(candidates, scores)):
            candidate.benefit = float(benefit)
            candidate.score = candidate.benefit / (1.0 + candidate.wsc)
            candidate.scoring_weights = weight_map
            candidate.scoring_values = dict(
                zip(names, details["normalized_values"][index])
            )
            candidate.scoring_contributions = dict(
                zip(names, details["contributions"][index])
            )
        return sorted(
            candidates,
            key=lambda item: (
                -item.score, -item.demand_coverage, -item.support,
                repr(item.rule.canonical_key),
            ),
        )

    if cfg.scoring_mode != "legacy":
        names = ("coverage", "reliability", "support", "stability", "diversity")
        raw = [
            [
                candidate.demand_coverage,
                candidate.reliability,
                float(candidate.support),
                candidate.stability,
                candidate.diversity,
            ]
            for candidate in candidates
        ]
        prior = (
            cfg.w_demand_coverage,
            abs(cfg.w_expansion_risk),
            cfg.w_support,
            cfg.w_stability,
            cfg.w_diversity,
        )
        lam = 1.0 if cfg.scoring_mode == "entropy" else cfg.entropy_lambda
        scores, weights, _, _ = weighted_scores(raw, prior, lam)
        weight_map = dict(zip(names, weights))
        for candidate, benefit in zip(candidates, scores):
            candidate.benefit = benefit
            candidate.score = benefit / (1.0 + candidate.wsc)
            candidate.scoring_weights = weight_map
        return sorted(
            candidates,
            key=lambda item: (
                -item.score, -item.demand_coverage, -item.support,
                repr(item.rule.canonical_key),
            ),
        )

    max_support = max((c.support for c in candidates), default=1)
    for candidate in candidates:
        norm_support = candidate.support / max_support
        candidate.score = (
            cfg.w_demand_coverage * candidate.demand_coverage
            + cfg.w_stability      * candidate.stability
            + cfg.w_diversity      * candidate.diversity
            + cfg.w_support        * norm_support
            + cfg.w_expansion_risk * candidate.expansion_risk
            + cfg.w_complexity     * candidate.complexity
        )
    return sorted(
        candidates,
        key=lambda item: (
            -item.score, -item.demand_coverage, -item.support,
            repr(item.rule.canonical_key),
        ),
    )


def pareto_preserving_order(candidates: Sequence[Candidate]) -> list[Candidate]:
    """Order scored candidates by non-dominated layers, then by score.

    A weighted score can push a useful two-constraint rule below the review
    budget even when no other candidate is uniformly better.  Non-dominated
    sorting preserves those trade-offs without consulting ground truth.  The
    existing score remains the tie-breaker within each Pareto layer.
    """

    remaining = list(candidates)
    ordered: list[Candidate] = []

    def dominates(left: Candidate, right: Candidate) -> bool:
        left_benefits = (
            left.demand_coverage,
            left.reliability,
            float(left.support),
            left.stability,
            left.diversity,
        )
        right_benefits = (
            right.demand_coverage,
            right.reliability,
            float(right.support),
            right.stability,
            right.diversity,
        )
        no_worse = (
            all(a >= b for a, b in zip(left_benefits, right_benefits))
            and left.wsc <= right.wsc
        )
        strictly_better = (
            any(a > b for a, b in zip(left_benefits, right_benefits))
            or left.wsc < right.wsc
        )
        return no_worse and strictly_better

    while remaining:
        front = [
            candidate
            for candidate in remaining
            if not any(
                dominates(other, candidate)
                for other in remaining
                if other is not candidate
            )
        ]
        front.sort(
            key=lambda item: (
                -item.score,
                -item.demand_coverage,
                -item.support,
                repr(item.rule.canonical_key),
            )
        )
        ordered.extend(front)
        front_ids = {id(candidate) for candidate in front}
        remaining = [
            candidate for candidate in remaining
            if id(candidate) not in front_ids
        ]
    return ordered
