"""Review selection using observed demand and bounded reviewer feedback only."""

from __future__ import annotations

from .models import Candidate


class CounterexampleMemory:
    """Short-lived confirmed denials, independent of deployed policy version.

    A review at batch b is valid for batches b+1 through b+ttl. Expiry is
    configured in advance, never triggered by ground-truth change schedules.
    A rejected candidate without a witness is not a negative example.
    """

    def __init__(self, ttl_batches: int = 2):
        if ttl_batches < 1:
            raise ValueError("feedback TTL must be positive")
        self.ttl_batches = ttl_batches
        self.expires: dict[tuple[str, str, str], int] = {}

    def add(self, witnesses, batch_id: int) -> None:
        for _candidate_id, permission in witnesses:
            self.expires[permission] = batch_id + self.ttl_batches

    def active(self, batch_id: int) -> set[tuple[str, str, str]]:
        self.expires = {p: end for p, end in self.expires.items() if end >= batch_id}
        return set(self.expires)

    def filter(self, candidates, semantics, current, batch_id):
        forbidden = self.active(batch_id)
        kept, blocked = [], []
        for candidate in candidates:
            # Current permits are not proposed additions and cannot make an
            # otherwise valid refinement fail review.
            if (semantics[candidate.candidate_id] - current) & forbidden:
                blocked.append(candidate)
            else:
                kept.append(candidate)
        return kept, blocked


def marginal_coverage_order(candidates, semantics, demand, current):
    """Greedy demand coverage with evidence score as deterministic tie-breaker.

    Does not prune zero marginal candidates: a previously selected overlapping
    proposal can be rejected. They remain eligible after diverse proposals.
    """

    remaining = list(candidates)
    covered = set()
    gains = {
        c.candidate_id: (semantics[c.candidate_id] - current) & demand
        for c in remaining
    }
    ordered: list[Candidate] = []
    while remaining:
        best = min(remaining, key=lambda c: (
            -len(gains[c.candidate_id] - covered),
            -c.score, c.wsc, repr(c.key),
        ))
        ordered.append(best)
        covered.update(gains[best.candidate_id])
        remaining.remove(best)
    return ordered
