"""Public-data-only source scheduling after native AHP/gates."""
from typing import Mapping, Sequence


def choose_source(ranked_ids: Sequence[str], origins: Mapping[str, str], feedback_index: int):
    """Select by fixed feedback ordinal; skips must not advance the caller's index."""
    if not 0 <= feedback_index < 10:
        raise ValueError('source schedule requires feedback index in [0, 9]')
    if not ranked_ids:
        return None
    if len(set(ranked_ids)) != len(ranked_ids):
        raise ValueError('candidate IDs must be unique')
    if any(origins.get(identity) not in {'M0', 'Q'} for identity in ranked_ids):
        raise ValueError('every eligible candidate requires an observed source')
    requested = 'M0' if feedback_index % 2 == 0 else 'Q'
    position = next((i for i, identity in enumerate(ranked_ids)
                     if origins[identity] == requested), 0)
    selected = ranked_ids[position]
    actual = origins[selected]
    return dict(candidate_id=selected, feedback_position=feedback_index + 1,
                requested_source=requested, actual_source=actual,
                borrowed=actual != requested,
                borrow_reason='requested_source_empty_after_native_gates' if actual != requested else None,
                AHP_rank=position + 1, eligible_count=len(ranked_ids))
