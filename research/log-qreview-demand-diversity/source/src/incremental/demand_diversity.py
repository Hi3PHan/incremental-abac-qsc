"""Within-batch demand exposure scheduling, without truth or source inputs."""
from dataclasses import dataclass
from fractions import Fraction
from .qreview import PublicCandidate

@dataclass(frozen=True)
class PublicDiversityCandidate:
    base: PublicCandidate
    novel_count: int
    def __post_init__(self):
        if not isinstance(self.novel_count,int) or not 0 <= self.novel_count <= self.base.demand_count:
            raise ValueError('novel demand count must be an integer subset of outstanding demand')
    @property
    def novel_q(self):
        return Fraction(self.novel_count**2,self.base.new_allow_count)/(1+Fraction(str(self.base.wsc)))
    @property
    def key(self):
        b=self.base
        return (-self.novel_q,-b.q,-b.ahp_score,b.canonical_key,b.candidate_id)


def choose(pool,public_counts,feedback_index,*,trace=False):
    if not 0 <= feedback_index < 10:raise ValueError('K10 feedback index required')
    items=[]
    for c in pool:
        n,d,novel=public_counts[c.candidate_id]
        items.append(PublicDiversityCandidate(PublicCandidate(c.candidate_id,repr(c.rule.canonical_key),n,d,c.wsc,c.score),novel))
    if not items:return None
    if len({c.base.candidate_id for c in items})!=len(items):raise ValueError('candidate IDs must be unique')
    ordered=sorted(items,key=lambda c:c.key) if trace else None
    chosen=ordered[0] if trace else min(items,key=lambda c:c.key)
    b=chosen.base
    result=dict(candidate_id=b.candidate_id,feedback_position=feedback_index+1,
        AHP_rank=next(i for i,c in enumerate(pool,1) if c.candidate_id==b.candidate_id),eligible_count=len(items),
        new_allow_count=b.new_allow_count,demand_count=b.demand_count,novel_count=chosen.novel_count,
        q_numerator=b.q.numerator,q_denominator=b.q.denominator,
        novel_q_numerator=chosen.novel_q.numerator,novel_q_denominator=chosen.novel_q.denominator)
    if trace:
        result['ranking']=[dict(candidate_id=c.base.candidate_id,rank=i,new_allow_count=c.base.new_allow_count,
            demand_count=c.base.demand_count,novel_count=c.novel_count,wsc=c.base.wsc,ahp_score=c.base.ahp_score,
            canonical_key=c.base.canonical_key,q_numerator=c.base.q.numerator,q_denominator=c.base.q.denominator,
            novel_q_numerator=c.novel_q.numerator,novel_q_denominator=c.novel_q.denominator) for i,c in enumerate(ordered,1)]
    return result
