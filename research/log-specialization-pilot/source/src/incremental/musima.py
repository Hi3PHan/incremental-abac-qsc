"""Deterministic MuSimA adapter for incremental negative-control experiments.

MuSimA describes a static subject/object/environment population and a policy.
This adapter folds each object/environment pair into one pipeline resource and
uses the unchanged permit policy as both deployed policy and ground truth.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
from typing import Mapping

from .evolution import EvolutionConfig, EvolutionScenario, PolicyChange
from .policy import PolicyRule


def _weights(kind: str, size: int, raw: Mapping) -> list[float]:
    if kind == "N":
        mean = float(raw.get("mean", (size + 1) / 2))
        variance = max(float(raw.get("variance", 1.0)), 1e-9)
        return [math.exp(-((i - mean) ** 2) / (2 * variance)) for i in range(1, size + 1)]
    if kind == "P":
        lam = max(float(raw.get("lambda", 1.0)), 1e-9)
        return [math.exp(-lam) * lam ** i / math.factorial(i) for i in range(size)]
    return [1.0] * size


def _assign(
    prefix: str,
    entity_count: int,
    value_counts: list[int],
    distributions: list[Mapping],
    rng: random.Random,
) -> dict[str, dict[str, str]]:
    entities: dict[str, dict[str, str]] = {}
    for entity_index in range(entity_count):
        attrs: dict[str, str] = {}
        for attr_index, value_count in enumerate(value_counts, start=1):
            distribution = distributions[attr_index - 1] if attr_index <= len(distributions) else {"distribution": "U"}
            # Seed each finite domain into the population before sampling so
            # generated ground-truth rules never become vacuous at small sizes.
            if entity_index < value_count:
                value_index = entity_index + 1
            else:
                weights = _weights(str(distribution.get("distribution", "U")), value_count, distribution)
                value_index = rng.choices(range(1, value_count + 1), weights=weights, k=1)[0]
            attrs[f"{prefix}A_{attr_index}"] = f"{prefix}A_{attr_index}_{value_index}"
        entities[f"{prefix}_{entity_index + 1}"] = attrs
    return entities


def scenario_from_spec(
    spec_path: str | Path,
    *,
    subject_size: int | None = None,
    object_size: int | None = None,
    environment_size: int | None = None,
    total_batches: int = 6,
    requests_per_batch: int = 160,
    invalid_request_fraction: float = 0.35,
    unmet_focus_fraction: float = 0.0,
    holdout_count: int = 0,
    seed: int = 42,
) -> EvolutionScenario:
    """Create a MuSimA scenario; zero holdouts is a negative control."""
    with open(spec_path, encoding="utf-8") as stream:
        spec = json.load(stream)

    n_subjects = int(subject_size or spec["subject_size"])
    n_objects = int(object_size or spec["object_size"])
    n_environments = int(environment_size or spec["environment_size"])
    rng = random.Random(seed)

    users = _assign(
        "S", n_subjects, list(map(int, spec["subject_attributes_values"])),
        list(spec.get("subject_distributions", [])), rng,
    )
    raw_objects = _assign(
        "O", n_objects, list(map(int, spec["object_attributes_values"])),
        list(spec.get("object_distributions", [])), rng,
    )
    environments = _assign(
        "E", n_environments, list(map(int, spec["environment_attributes_values"])),
        list(spec.get("environment_distributions", [])), rng,
    )

    # The current incremental core has subject/resource/action dimensions.
    # Preserve MuSimA environment information by treating (object, environment)
    # as a composite resource and retaining both IDs as explicit attributes.
    objects: dict[str, dict[str, str]] = {}
    for object_id, object_attrs in raw_objects.items():
        for environment_id, environment_attrs in environments.items():
            composite_id = f"{object_id}@{environment_id}"
            objects[composite_id] = {
                "object_id": object_id,
                "environment_id": environment_id,
                **object_attrs,
                **environment_attrs,
            }

    subject_domains = list(map(int, spec["subject_attributes_values"]))
    object_domains = list(map(int, spec["object_attributes_values"]))
    environment_domains = list(map(int, spec["environment_attributes_values"]))
    permit_count = int(spec.get("permit_rules_count", spec.get("rules_count", 0)))
    if not 0 <= holdout_count <= permit_count:
        raise ValueError("holdout_count must be between zero and permit_rules_count")
    rules: list[PolicyRule] = []
    for index in range(permit_count):
        sa = index % len(subject_domains) + 1
        oa = index % len(object_domains) + 1
        ea = index % len(environment_domains) + 1
        sv = index % min(subject_domains[sa - 1], n_subjects) + 1
        ov = index % min(object_domains[oa - 1], n_objects) + 1
        ev = index % min(environment_domains[ea - 1], n_environments) + 1
        rules.append(PolicyRule(
            rule_id=f"musima:{index + 1}",
            subject_conditions=((f"SA_{sa}", frozenset({f"SA_{sa}_{sv}"})),),
            object_conditions=(
                (f"EA_{ea}", frozenset({f"EA_{ea}_{ev}"})),
                (f"OA_{oa}", frozenset({f"OA_{oa}_{ov}"})),
            ),
            actions=frozenset({"access"}),
            source="ground_truth",
        ))

    config = EvolutionConfig(
        total_batches=total_batches,
        requests_per_batch=requests_per_batch,
        invalid_request_fraction=invalid_request_fraction,
        unmet_focus_fraction=unmet_focus_fraction,
        seed=seed,
    )
    held_out = rules[-holdout_count:] if holdout_count else []
    base_rules = rules[:-holdout_count] if holdout_count else rules
    gap = max(1, total_batches // (holdout_count + 1))
    changes = [
        PolicyChange(batch_id=gap * (index + 1), added_rule=rule)
        for index, rule in enumerate(held_out)
    ]
    return EvolutionScenario(users, objects, base_rules, changes=changes, config=config)
