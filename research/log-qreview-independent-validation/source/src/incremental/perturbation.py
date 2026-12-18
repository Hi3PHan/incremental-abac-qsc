"""Controlled event-log perturbations for sensitivity experiments."""

from __future__ import annotations

from dataclasses import replace
import random
from typing import Sequence

from .models import AuthorizationDecisionRecord


class PerturbedScenario:
    """Scenario proxy that degrades generated event records reproducibly."""

    def __init__(
        self,
        base,
        *,
        missing_attribute_fraction: float = 0.0,
        timestamp_jitter: int = 0,
        shuffle_fraction: float = 0.0,
        duplicate_fraction: float = 0.0,
        seed: int = 0,
    ) -> None:
        self.base = base
        self.users = base.users
        self.objects = base.objects
        self.base_rules = base.base_rules
        self.changes = base.changes
        self.config = base.config
        self._missing = missing_attribute_fraction
        self._jitter = timestamp_jitter
        self._shuffle = shuffle_fraction
        self._duplicate = duplicate_fraction
        self._rng = random.Random(seed)

    def initial_policy(self):
        return self.base.initial_policy()

    def ground_truth_rules(self, batch_id: int):
        return self.base.ground_truth_rules(batch_id)

    def generate_batch(self, batch_id, current_rules, policy_version, **kwargs):
        records = self.base.generate_batch(batch_id, current_rules, policy_version, **kwargs)
        changed: list[AuthorizationDecisionRecord] = []
        for record in records:
            request = record.request
            subject = dict(request.subject_attributes)
            obj = dict(request.object_attributes)
            if self._rng.random() < self._missing:
                target = subject if self._rng.random() < 0.5 else obj
                if target:
                    target.pop(self._rng.choice(sorted(target)))
            timestamp = request.timestamp + (
                self._rng.randint(-self._jitter, self._jitter) if self._jitter else 0
            )
            observed_batch = max(
                0,
                min(self.config.total_batches - 1, timestamp // 1_000_000),
            )
            changed.append(replace(
                record,
                request=replace(
                    request,
                    batch_id=observed_batch,
                    timestamp=timestamp,
                    subject_attributes=subject,
                    object_attributes=obj,
                ),
            ))

        swaps = round(len(changed) * self._shuffle)
        indices = list(range(len(changed)))
        self._rng.shuffle(indices)
        chosen = indices[:swaps]
        values = [changed[index] for index in chosen]
        self._rng.shuffle(values)
        for index, value in zip(chosen, values):
            changed[index] = value

        changed.sort(key=lambda record: record.request.timestamp)

        duplicate_count = round(len(changed) * self._duplicate)
        if duplicate_count and changed:
            changed.extend(self._rng.choice(changed) for _ in range(duplicate_count))
        return changed
