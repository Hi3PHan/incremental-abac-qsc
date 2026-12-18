"""Experiment-only imperfect feedback; randomness independent of review calls."""
from hashlib import sha256
import json

SCENARIOS=('clean','false_reject_5pct','symmetric_flip_5pct','negative_feedback_lag2','stale_truth_lag1batch')
SALT=8675309

def coin(seed,dataset,batch,canonical):
    key=json.dumps([SALT,seed,dataset,batch,repr(canonical)],separators=(',',':')).encode()
    # Integer threshold avoids platform RNG/call-count coupling differences.
    return int.from_bytes(sha256(key).digest()[:8],'big')

class FeedbackContext:
    def __init__(self,engine,dataset,seed,scenario):
        if scenario not in SCENARIOS:raise ValueError(scenario)
        self.engine=engine;self.dataset=dataset;self.seed=seed;self.scenario=scenario;self.batch=0
        self.events=[];self.inferences=[];self.stale_truth=set()

    def begin(self,batch):
        self.batch=batch
        if self.scenario=='stale_truth_lag1batch':
            self.stale_truth=self.engine.reviewer_semantic_cache.policy(
                self.engine.scenario.ground_truth_rules(max(0,batch-1)),self.engine.scenario.users,self.engine.scenario.objects)

    def answer(self,candidate,new_allow,valid,nominal_position,actual_position,truth):
        draw=coin(self.seed,self.dataset,self.batch,candidate.rule.canonical_key)
        flip=draw*20 < 2**64
        if self.scenario=='false_reject_5pct':approve=valid and not flip
        elif self.scenario=='symmetric_flip_5pct':approve=bool(new_allow) and (not valid if flip else valid)
        elif self.scenario=='stale_truth_lag1batch':approve=bool(new_allow and new_allow<=self.stale_truth)
        else:approve=valid
        self.events.append(dict(batch=self.batch,candidate_id=candidate.candidate_id,
            canonical=repr(candidate.rule.canonical_key),nominal_position=nominal_position,
            actual_position=actual_position,coin_uint64=draw,true_valid=valid,approve=approve,
            new_allow_count=len(new_allow),new_invalid_count=len(new_allow-truth),
            false_approval=bool(approve and not valid),false_rejection=bool(not approve and valid),
            decision_truth_batch=max(0,self.batch-1) if self.scenario=='stale_truth_lag1batch' else self.batch))
        return approve

    def inferred(self,candidate,new_allow,witness,nominal_position,actual_position,truth):
        self.inferences.append(dict(batch=self.batch,candidate_id=candidate.candidate_id,
            nominal_position=nominal_position,after_actual_feedback=actual_position,
            new_allow_count=len(new_allow),new_invalid_count=len(new_allow-truth),
            truly_valid=bool(new_allow and new_allow<=truth),**witness))
