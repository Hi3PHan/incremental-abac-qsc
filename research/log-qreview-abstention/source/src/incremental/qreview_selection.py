"""Adapt native eligible candidates and exact public counts to the frozen Q ranker."""
from .qreview import PublicCandidate, rank, trace as ranking_trace


def choose_q(pool, public_counts, feedback_index, *, trace=False):
    if not 0 <= feedback_index < 10:
        raise ValueError('Q-review requires a K10 feedback index')
    items=[PublicCandidate(c.candidate_id,repr(c.rule.canonical_key),
        *public_counts[c.candidate_id],c.wsc,c.score) for c in pool]
    if not items:
        return None
    if trace:
        chosen=rank(items)[0]
    else:
        # The full sorted list is unnecessary when only the next feedback is used.
        # This is the same total order as the frozen ranker, including all ties.
        if len({c.candidate_id for c in items}) != len(items):
            raise ValueError('candidate IDs must be unique; semantic duplicates are retained')
        chosen=min(items,key=lambda c:(-c.q,-c.ahp_score,c.canonical_key,c.candidate_id))
    result=dict(candidate_id=chosen.candidate_id,feedback_position=feedback_index+1,
        AHP_rank=next(i for i,c in enumerate(pool,1) if c.candidate_id==chosen.candidate_id),
        eligible_count=len(items),new_allow_count=chosen.new_allow_count,demand_count=chosen.demand_count,
        q_numerator=chosen.q.numerator,q_denominator=chosen.q.denominator)
    if trace:
        result['ranking']=ranking_trace(items)
    return result
