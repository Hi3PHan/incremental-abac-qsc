import pytest

from tests.test_relational_log_ab import multihop_graph,training_events
from src.research.relational_log import RelationalLogLearner
from src.research.relational_queries import QueryScheduler


@pytest.mark.parametrize('strategy',['random','directed'])
def test_queries_are_shared_unique_budgeted_and_disjoint_from_all_heldout_labels(strategy):
    graph=multihop_graph();train=training_events();learners=[RelationalLogLearner(method=m) for m in ['A','B']]
    for l in learners:l.fit(graph,train)
    excluded={o.permission for o in train}|{('u2peer','d2','read')}
    scheduler=QueryScheduler(graph,strategy=strategy,seed=13,excluded=excluded,
        held_subjects=['u1peer'],held_resources=['d3'],budget=4)
    first=scheduler.select_batch(learners,train,size=2);second=scheduler.select_batch(learners,train,size=25)
    assert len(first+second)==4 and scheduler.select_batch(learners,train)==[]
    assert len(set(first+second))==4
    assert all(s!='u1peer' and r!='d3' and q not in excluded for q in first+second for s,r,a in [q])
    replay=QueryScheduler(graph,strategy=strategy,seed=13,excluded=excluded,
        held_subjects=['u1peer'],held_resources=['d3'],budget=4)
    assert replay.select_batch(learners,train,size=2)==first
    assert all(t['selected_before_label'] for t in scheduler.trace)


def test_empty_query_pool_is_reported_without_exceeding_budget():
    graph=multihop_graph();train=training_events();learners=[RelationalLogLearner(method=m) for m in ['A','B']]
    for l in learners:l.fit(graph,train)
    scheduler=QueryScheduler(graph,strategy='directed',seed=1,held_subjects=graph.users,budget=200)
    assert scheduler.select_batch(learners,train)==[] and not scheduler.queried
