"""Frozen feedback-trained selection; predictor accepts public numbers only."""
from dataclasses import dataclass
from math import exp,fsum,isfinite,log1p
from .qreview import PublicCandidate
from .approval_weights import MEANS,SCALES,INTERCEPT,WEIGHTS

@dataclass(frozen=True)
class PublicApproval(PublicCandidate):
    support: float
    stability: float
    diversity: float
    subject_terms: int
    object_terms: int

    def __post_init__(self):
        super().__post_init__()
        if not all(isfinite(v) for v in [self.support,self.stability,self.diversity]) or self.support<0 or self.subject_terms<0 or self.object_terms<0:
            raise ValueError('finite public support and nonnegative term counts required')

    @property
    def features(self):
        n,d=self.new_allow_count,self.demand_count
        return (log1p(n),log1p(d),d/n,log1p(self.wsc),log1p(self.support),self.stability,self.diversity,
                self.subject_terms,self.object_terms,self.ahp_score,log1p(n-d))

    @property
    def logit(self):
        return INTERCEPT+fsum(w*((v-m)/s) for v,m,s,w in zip(self.features,MEANS,SCALES,WEIGHTS))

    @property
    def score_int(self):return round(self.logit*100_000_000)

    @property
    def probability(self):
        x=self.logit
        return 1/(1+exp(-x)) if x>=0 else exp(x)/(1+exp(x))


def rank(items):
    if len({c.candidate_id for c in items})!=len(items):raise ValueError('duplicate candidate IDs')
    return sorted(items,key=lambda c:(-c.score_int,-c.q,-c.ahp_score,c.canonical_key,c.candidate_id))


def choose_approval(pool,public_counts,feedback_index,*,trace=False):
    if not 0<=feedback_index<10:raise ValueError('K10 feedback index required')
    items=[PublicApproval(c.candidate_id,repr(c.rule.canonical_key),*public_counts[c.candidate_id],c.wsc,c.score,
                          float(c.support),c.stability,c.diversity,len(c.rule.subject_conditions),len(c.rule.object_conditions)) for c in pool]
    if not items:return None
    ordered=rank(items);chosen=ordered[0]
    result=dict(candidate_id=chosen.candidate_id,feedback_position=feedback_index+1,
                AHP_rank=next(i for i,c in enumerate(pool,1) if c.candidate_id==chosen.candidate_id),
                eligible_count=len(items),new_allow_count=chosen.new_allow_count,demand_count=chosen.demand_count,
                q_numerator=chosen.q.numerator,q_denominator=chosen.q.denominator,
                approval_score_int=chosen.score_int,approval_probability=chosen.probability)
    if trace:
        result['ranking']=[dict(candidate_id=c.candidate_id,rank=i,canonical_key=c.canonical_key,
                               new_allow_count=c.new_allow_count,demand_count=c.demand_count,wsc=c.wsc,ahp_score=c.ahp_score,
                               q_numerator=c.q.numerator,q_denominator=c.q.denominator,q=float(c.q),
                               approval_logit=c.logit,approval_score_int=c.score_int,approval_probability=c.probability)
                           for i,c in enumerate(ordered,1)]
    return result


def defer_choice(pool, public_counts, feedback_index, *, trace=False):
    """Predeclared half-probability stop, after at least one actual feedback."""
    if feedback_index < 1:
        return None
    choice = choose_approval(pool, public_counts, feedback_index, trace=trace)
    return choice if choice is not None and choice['approval_score_int'] < 0 else None
