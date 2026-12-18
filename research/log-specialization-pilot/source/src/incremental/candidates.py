"""Generate and rank ABAC policy-change candidates from demand bicliques."""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
from typing import Iterable, Mapping, Sequence

from src.biclique import Biclique
from .demand_graph import DemandGraphStore
from .models import AuthorizationDecisionRecord, Candidate
from .policy import PolicyRule, SemanticCache, policy_semantics, rule_semantics
from .weighting import WeightCalibrator, weighted_scores
from .compaction import simplify_candidate


@dataclass(frozen=True)
class CandidateConfig:
    direct_specialization: bool = False
    specialization_max_per_source: int = 8
    specialization_max_per_batch: int = 128
    new_allow_evidence: bool = False
    retain_representations: bool = False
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
    drop_one_generalization: bool = False
    max_generalizations_per_rule: int = 8
    max_generalizations_per_batch: int = 128
    simplify_before_generalization: bool = False
    generalization_order: str = "forward"  # forward | reverse_sources | reverse_predicates
    partition_seed_mode: str = "disabled"  # disabled | rejected | all
    partition_max_per_source: int = 8
    partition_max_per_batch: int = 128
    partition_min_users: int = 2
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
) -> tuple[int, set[int]]:
    support = 0
    batches: set[int] = set()
    graph = graph_store.graph_for(action)
    for subject in biclique.users:
        for obj in biclique.resources:
            if graph.has_edge(subject, obj):
                data = graph[subject][obj]
                support += int(data.get("count", 0))
                batches.update(data.get("batches", set()))
    return support, batches

def _biclique_sort_key(biclique: Biclique) -> tuple:
    """Order bicliques deterministically, preferring the largest evidence set."""

    return (
        -(len(biclique.users) * len(biclique.resources)),
        -len(biclique.users),
        -len(biclique.resources),
        tuple(sorted(map(str, biclique.users))),
        tuple(sorted(map(str, biclique.resources))),
    )


def _attribute_groups(nodes, catalog, resolve, excluded):
    """Observable attribute-homogeneous subsets; identifiers are never predicates."""
    nodes = frozenset(nodes)
    groups = {nodes: ("", "")}
    buckets = {}
    for node in sorted(nodes):
        for name, value in sorted(catalog[resolve(node)].items()):
            if str(name).lower() in excluded or value is None:
                continue
            values = value if isinstance(value, (set, frozenset)) else (value,)
            for item in sorted(map(str, values)):
                buckets.setdefault((str(name), item), set()).add(node)
    for label, members in sorted(buckets.items()):
        groups.setdefault(frozenset(members), label)
    return sorted(groups, key=lambda members: (-len(members), groups[members], tuple(sorted(members))))


def _seed_sources(index, store, users, objects, config, count):
    """Keep every native source first; add a finite observable partition pool."""
    native = [(action, b) for action in sorted(index)
              for b in sorted(index[action], key=_biclique_sort_key)]
    for action, biclique in native:
        yield action, biclique, None
    if config.partition_seed_mode == "disabled":
        return
    proposals = 0
    seen = {(action, b.users, b.resources) for action, b in native}
    for action, parent in native:
        if proposals >= config.partition_max_per_batch:
            count("partition_batch_budget_exhausted")
            break
        if config.partition_seed_mode == "rejected":
            sc = _shared_conditions(map(store.subject_id, parent.users), users, config.excluded_subject_attributes,
                                    config.condition_mode, config.dominant_threshold)
            oc = _shared_conditions(map(store.object_id, parent.resources), objects, config.excluded_object_attributes,
                                    config.condition_mode, config.dominant_threshold)
            if (sc or oc) and (not config.require_both_sides or (sc and oc)):
                continue
        subject_groups = _attribute_groups(parent.users, users, store.subject_id, config.excluded_subject_attributes)
        object_groups = _attribute_groups(parent.resources, objects, store.object_id, config.excluded_object_attributes)
        used = 0
        for subject in subject_groups:
            if len(subject) < config.partition_min_users:
                continue
            for resource in object_groups:
                if used >= config.partition_max_per_source or proposals >= config.partition_max_per_batch:
                    break
                key = action, subject, resource
                if key in seen:
                    continue
                seen.add(key)
                used += 1
                proposals += 1
                count("partition_seed_proposals")
                yield action, Biclique(subject, resource), dict(
                    kind="attribute_partition", action=action,
                    parent_subjects=sorted(parent.users), parent_objects=sorted(parent.resources),
                    source_subjects=sorted(subject), source_objects=sorted(resource))
            if used >= config.partition_max_per_source:
                count("partition_source_budget_exhausted")
                break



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
    diagnostics: dict | None = None,
) -> list[Candidate]:
    config = config or CandidateConfig()
    if config.partition_seed_mode not in {"disabled", "rejected", "all"}:
        raise ValueError(f"unknown partition seed mode: {config.partition_seed_mode}")
    if min(config.partition_max_per_source, config.partition_max_per_batch) < 0 or config.partition_min_users < 1:
        raise ValueError("partition budgets must be nonnegative and minimum users positive")
    if config.generalization_order not in {"forward","reverse_sources","reverse_predicates"}:
        raise ValueError(f"unknown generalization order: {config.generalization_order}")
    demand_records = list(active_demand_records)
    requested = {record.request.permission for record in demand_records}
    current_semantics = (
        semantic_cache.policy(current_rules, users, objects)
        if semantic_cache is not None
        else policy_semantics(current_rules, users, objects)
    )
    seen_keys: set[tuple] = set()
    candidates: list[Candidate] = []
    originals = {}
    def count(name, amount=1):
        if diagnostics is not None:
            diagnostics[name] = diagnostics.get(name, 0) + amount

    if diagnostics is not None:
        diagnostics["ancestry"] = {}
        diagnostics["source_trace"] = []

    for action, biclique, partition_parent in _seed_sources(
        biclique_index, graph_store, users, objects, config, count
    ):
        count("source_bicliques" if partition_parent is None else "partition_sources")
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
        if diagnostics is not None:
            diagnostics['source_trace'].append(dict(action=action,subjects=sorted(biclique.users),
                objects=sorted(biclique.resources),subject_conditions=subject_conditions,
                object_conditions=object_conditions,partition=partition_parent is not None,
                grammar_eligible=bool((subject_conditions or object_conditions) and
                    (not config.require_both_sides or subject_conditions and object_conditions))))
        if not subject_conditions and not object_conditions:
            count("empty_conditions")
            continue
        if config.require_both_sides and (not subject_conditions or not object_conditions):
            count("one_sided_rejected")
            continue

        provisional = PolicyRule(
            rule_id="candidate",
            subject_conditions=subject_conditions,
            object_conditions=object_conditions,
            actions=frozenset({action}),
            source="candidate",
        )
        raw_provisional = provisional
        if config.simplify_before_generalization:
            before_wsc=provisional.complexity
            provisional=simplify_candidate(provisional,users,objects,semantic_cache or SemanticCache())
            count("candidate_simplification_wsc_saved",before_wsc-provisional.complexity)
        rule = PolicyRule(
            rule_id=_candidate_id(provisional),
            subject_conditions=provisional.subject_conditions,
            object_conditions=provisional.object_conditions,
            actions=provisional.actions,
            source="candidate",
        )
        if rule.canonical_key in seen_keys:
            count("duplicate_base")
            continue
        seen_keys.add(rule.canonical_key)
        if config.retain_representations:
            originals[rule.rule_id] = raw_provisional

        if partition_parent is not None:
            count("partition_semantic_requests")
        cover = (
            semantic_cache.rule(rule, users, objects)
            if semantic_cache is not None
            else rule_semantics(rule, users, objects)
        )
        new_allow = cover - current_semantics
        covered_demand = new_allow & requested
        if not new_allow or not covered_demand:
            count("no_new_allow" if not new_allow else "no_demand_overlap")
            continue

        support, batches = _edge_evidence(graph_store, action, biclique)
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
        count("base_candidates")
        if partition_parent is not None:
            count("partition_candidates_retained")
            if diagnostics is not None:
                diagnostics["ancestry"][rule.rule_id] = partition_parent
    if config.drop_one_generalization and config.retain_representations:
        from .completion import representation_children
        sources = list(candidates)
        if config.generalization_order == 'reverse_sources': sources.reverse()
        candidates.extend(representation_children(sources, originals, config, users, objects,
            semantic_cache or SemanticCache(), current_semantics, requested, seen_keys, count,
            diagnostics['ancestry'] if diagnostics is not None else None))
    if config.drop_one_generalization and not config.retain_representations:
        generalized = 0
        sources=list(candidates)
        if config.generalization_order=="reverse_sources":
            sources.reverse()
        for original in sources:
            if generalized >= config.max_generalizations_per_batch:
                count("batch_budget_exhausted")
                break
            predicates = [("subject", i) for i in range(len(original.rule.subject_conditions))]
            predicates += [("object", i) for i in range(len(original.rule.object_conditions))]
            if config.generalization_order=="reverse_predicates":
                predicates.reverse()
            if len(predicates) > config.max_generalizations_per_rule:
                count("source_budget_exhausted")
            for side, index in predicates[:config.max_generalizations_per_rule]:
                if generalized >= config.max_generalizations_per_batch:
                    break
                subject = original.rule.subject_conditions
                resource = original.rule.object_conditions
                if side == "subject":
                    subject = subject[:index] + subject[index + 1:]
                else:
                    resource = resource[:index] + resource[index + 1:]
                if not subject and not resource:
                    continue
                provisional = replace(original.rule, subject_conditions=subject, object_conditions=resource)
                rule = replace(provisional, rule_id=_candidate_id(provisional))
                if rule.canonical_key in seen_keys:
                    count("duplicate_generalization")
                    continue
                seen_keys.add(rule.canonical_key)
                generalized += 1
                count("generalizations_attempted")
                cover = (semantic_cache.rule(rule, users, objects) if semantic_cache
                         else rule_semantics(rule, users, objects))
                new = cover - current_semantics
                if not new or not (new & requested):
                    count("generalizations_unusable")
                    continue
                risk = len(new - requested) / len(new)
                candidates.append(replace(original, candidate_id=rule.rule_id, rule=rule,
                    kind="GENERALIZE", demand_coverage=len(new & requested) / max(1, len(requested)),
                    expansion_risk=risk, reliability=1.0-risk, wsc=float(rule.complexity),
                    complexity=min(1.0, rule.complexity / 10.0), new_allow_count=len(new),
                    scoring_weights={}, scoring_values={}, scoring_contributions={},
                ))
                count("generalizations_retained")
                if diagnostics is not None:
                    diagnostics["ancestry"][rule.rule_id] = dict(parent=original.candidate_id, side=side, index=index)
    if config.new_allow_evidence:
        from .completion import refresh_evidence
        refresh_evidence(candidates, demand_records, current_semantics, users, objects,
                         semantic_cache or SemanticCache(), current_batch)
    if config.direct_specialization:
        from .specialization import specialization_children
        candidates.extend(specialization_children(
            candidates, demand_records, current_semantics, users, objects,
            semantic_cache or SemanticCache(), current_batch, config, diagnostics))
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
