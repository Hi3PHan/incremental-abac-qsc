import itertools
import json
import numpy as np
import pytest
from src.research.representation_diagnostics import ideal_group_ceiling,FastPatternCache
from src.research.negative_pattern_mining import GraphPatternCache,NegativePatternMiner
from tests.test_relational_log_ab import multihop_graph,training_events
from src.research.log_adapter import scoped_observations


@pytest.mark.parametrize('threshold',[.9,.95,.99])
def test_integer_group_optimizer_matches_exhaustive_subsets(threshold):
    groups=[(10,0),(4,1),(7,3),(1,0),(0,80),(4,1)]
    k={.9:9,.95:19,.99:99}[threshold]
    best=0
    for chosen in itertools.product([0,1],repeat=len(groups)):
        tp=sum(p*x for (p,n),x in zip(groups,chosen));fp=sum(n*x for (p,n),x in zip(groups,chosen))
        if tp and k*fp<=tp:best=max(best,tp)
    r=ideal_group_ceiling(groups,threshold)
    json.dumps(r)
    assert r['exact'] and r['selected_tp']==best
    assert r['recall_max']==best/sum(p for p,n in groups)


def test_group_cannot_be_fractionally_split_and_precision_is_global():
    # Pure positives provide credit; low-purity groups can still be admitted.
    r=ideal_group_ceiling([(19,0),(1,1)],.95)
    assert r['selected_tp']==20 and r['selected_fp']==1
    r=ideal_group_ceiling([(1,0),(100,20)],.9)
    assert r['selected_tp']==1 and r['recall_max']==1/101
    assert r['impossible_recall_90']


def test_undefined_recall_and_zero_credit():
    assert ideal_group_ceiling([(0,7)],.9)['recall_max'] is None
    assert ideal_group_ceiling([(9,1),(1,1)],.9)['selected_tp']==9


def test_vectorized_cache_preserves_raw_matrix_and_learned_policy():
    g=multihop_graph();rows,_=scoped_observations(training_events(),g,as_of=0,policy_epoch='0')
    slow=GraphPatternCache(g);fast=FastPatternCache(g);key=('User','Document','read')
    a,x=slow.matrix(key,rows,);b,y=fast.matrix(key,rows)
    assert a==b and np.array_equal(x,y)
    slow_m=NegativePatternMiner(cache=slow);fast_m=NegativePatternMiner(cache=fast)
    slow_m.fit(g,training_events());fast_m.fit(g,training_events())
    assert slow_m.policy==fast_m.policy and slow_m.report['training']==fast_m.report['training']
