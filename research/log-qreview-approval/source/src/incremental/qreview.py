"""Pure public-count ranking. No file access, labels, origins, or native engine."""
from dataclasses import dataclass
from fractions import Fraction
from math import isfinite
from typing import Sequence

@dataclass(frozen=True)
class PublicCandidate:
    candidate_id: str
    canonical_key: str
    new_allow_count: int
    demand_count: int
    wsc: float
    ahp_score: float

    def __post_init__(self):
        if not isinstance(self.new_allow_count,int) or not isinstance(self.demand_count,int):
            raise ValueError('permission counts must be integers')
        if self.new_allow_count<=0 or not 0<=self.demand_count<=self.new_allow_count:
            raise ValueError('ranker accepts only native-eligible nonempty NewAllow counts')
        if not isfinite(self.wsc) or self.wsc<0 or not isfinite(self.ahp_score):
            raise ValueError('finite native WSC/AHP required')

    @property
    def q(self):
        # Native WSC is an integer-valued float. Rational ordering avoids
        # introducing an epsilon or changing a mathematical tie after rounding.
        return Fraction(self.demand_count**2,self.new_allow_count)/(1+Fraction(str(self.wsc)))


def rank(candidates: Sequence[PublicCandidate]):
    ids=[c.candidate_id for c in candidates]
    if len(ids)!=len(set(ids)):
        raise ValueError('candidate IDs must be unique; semantic duplicates are retained')
    return sorted(candidates,key=lambda c:(-c.q,-c.ahp_score,c.canonical_key,c.candidate_id))


def trace(candidates: Sequence[PublicCandidate]):
    return [dict(candidate_id=c.candidate_id,rank=i,new_allow_count=c.new_allow_count,
                 demand_count=c.demand_count,wsc=c.wsc,ahp_score=c.ahp_score,
                 canonical_key=c.canonical_key,q_numerator=c.q.numerator,
                 q_denominator=c.q.denominator,q=float(c.q))
            for i,c in enumerate(rank(candidates),1)]
