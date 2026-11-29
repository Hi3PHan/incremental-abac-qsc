"""Read-only score/snapshot instrumentation around the unchanged mining engine."""
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
import time

from src.incremental import candidates as candidate_module
from src.incremental import pipeline as pipeline_module

FEATURES=('coverage','reliability','support','stability','diversity')


def raw_features(c):
    return dict(coverage=c.demand_coverage,reliability=c.reliability,support=float(c.support),
                stability=c.stability,diversity=c.diversity)


@contextmanager
def observe(experiment, capture=False):
    if not experiment.config.completion_trace:
        yield
        return
    original_rank=candidate_module.rank_candidates
    pipeline_rank=pipeline_module.rank_candidates
    original_generate=pipeline_module.generate_pool
    state={'batch':None,'generation':False,'review_ordinal':0}
    experiment.ranking_observations=[]
    experiment.common_snapshots=[]
    experiment.observation_seconds=0.

    def rank(*args,**kwargs):
        batch=kwargs.get('current_batch',0)
        cal=kwargs.get('calibrator')
        stage='generation' if state['generation'] else ('initial' if cal is experiment.candidate_calibrator else 'review')
        snapshot=experiment.common_snapshots[-1] if capture and stage=='initial' and experiment.common_snapshots else None
        if snapshot is not None:
            start=time.perf_counter()
            snapshot['calibrator_before_initial']=deepcopy(cal)
            experiment.observation_seconds+=time.perf_counter()-start
        result=original_rank(*args,**kwargs)
        start=time.perf_counter()
        if snapshot is not None:snapshot['initial_ranked_pool']=deepcopy(result)
        if stage=='review':state['review_ordinal']+=bool(result)
        if result and cal is not None and cal.history:
            detail=deepcopy(cal.history[-1])
        elif result:
            matrix=[raw_features(c) for c in result]
            detail=dict(normalization_bounds=[(min(r[k] for r in matrix),max(r[k] for r in matrix)) for k in FEATURES],
                        weights=[result[0].scoring_weights[k] for k in FEATURES],frozen=False,recalibrated=False)
        else:
            detail=dict(normalization_bounds=None,weights=None,frozen=False,recalibrated=False)
        experiment.ranking_observations.append(dict(batch=batch,stage=stage,
            review_ordinal=state['review_ordinal'] if stage=='review' else None,
            normalization=detail,candidates=[dict(candidate_id=c.candidate_id,raw=raw_features(c),
                normalized=dict(c.scoring_values),weights=dict(c.scoring_weights),
                benefit=c.benefit,score=c.score,wsc=c.wsc,new_allow_count=c.new_allow_count)
                for c in result]))
        experiment.observation_seconds+=time.perf_counter()-start
        return result

    def generate(*args,**kwargs):
        state.update(batch=kwargs['current_batch'],generation=True,review_ordinal=0)
        try:result=original_generate(*args,**kwargs)
        finally:state['generation']=False
        if capture:
            start=time.perf_counter()
            index,graph,users,objects,policy,records=args[:6]
            experiment.common_snapshots.append(dict(batch=kwargs['current_batch'],index=deepcopy(index),
                graph=deepcopy(graph),users=users,objects=objects,policy=deepcopy(policy),
                records=[replace(r,ground_truth_label=None) for r in records],
                promoted_records=[replace(r,ground_truth_label=None) for r in kwargs.get('promoted_records',records)],
                config=kwargs['config'],pool=deepcopy(result)))
            experiment.observation_seconds+=time.perf_counter()-start
        return result

    candidate_module.rank_candidates=rank
    pipeline_module.rank_candidates=rank
    pipeline_module.generate_pool=generate
    try:yield
    finally:
        candidate_module.rank_candidates=original_rank
        pipeline_module.rank_candidates=pipeline_rank
        pipeline_module.generate_pool=original_generate
