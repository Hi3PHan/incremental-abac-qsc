"""Batch-local inference from actual negative review; no oracle or target input.

A rejected nonempty NewAllow R contains at least one forbidden permission.
All subsequently approved permissions are valid. Consequently R-current
still contains a forbidden permission, and any candidate containing that
whole remainder is also invalid. The certificate does not identify which
permission is invalid. A new memory is required for each batch.
"""
from dataclasses import dataclass, field


@dataclass
class RejectionMemory:
    certificates: list = field(default_factory=list)

    def rejected(self, candidate_id, new_allow, feedback_position):
        if not new_allow:
            raise ValueError('only nonempty, actually rejected NewAllow is evidence')
        self.certificates.append((candidate_id, frozenset(new_allow), feedback_position))

    def witness(self, candidate_cover, current):
        new = candidate_cover - current
        for identity, scope, position in self.certificates:
            residual = scope - current
            if residual and residual <= new:
                return dict(rejected_candidate_id=identity,
                            rejected_feedback_position=position,
                            residual_rejected_count=len(residual),
                            candidate_new_allow_count=len(new))
        return None
