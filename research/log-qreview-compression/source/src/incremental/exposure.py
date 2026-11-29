"""Truth-informed sampling for diagnostics only, never a mining feature.

Keep eight logical review windows/activations fixed while varying unique
post-activation target exposure. Request counts consequently differ.
"""
from dataclasses import replace
import random

from .policy import SemanticCache
from .replay import ReplayScenario


def exposure_tape(reference, background, coverage):
    if not 0 < coverage <= 1:
        raise ValueError("coverage must be in (0, 1]")
    cache = SemanticCache()
    targets = []
    for change in reference.changes:
        before = cache.policy(reference.ground_truth_rules(change.batch_id-1), reference.users, reference.objects)
        delta = cache.rule(change.added_rule, reference.users, reference.objects)-before
        if delta:
            targets.append((change.batch_id, delta))
    target_union = set().union(*(d for _,d in targets))
    windows = [[] for _ in range(reference.config.total_batches)]
    # Keep background order and pre-activation invalid requests. Remove valid
    # target events so high original coverage cannot defeat the intervention.
    for item in background:
        permission = item["subject"],item["object"],item["action"]
        if not (item["truth_permit"] and permission in target_union):
            windows[item["index"]//120].append(dict(item))
    for target_id,(activation,delta) in enumerate(targets):
        pool = sorted(delta)
        random.Random(reference.config.seed+910_000+target_id).shuffle(pool)
        count = max(1, round(coverage*len(pool)))
        for i,(subject,obj,action) in enumerate(pool[:count]):
            batch = activation+i%(reference.config.total_batches-activation)
            windows[batch].append(dict(subject=subject,object=obj,action=action,truth_permit=True))
    tape=[]
    for batch,items in enumerate(windows):
        # Equal randomization mechanism at each dose; no sorting by the hidden
        # target label is exposed to the miner.
        random.Random(reference.config.seed+920_000+batch).shuffle(items)
        for item in items:
            tape.append(dict(item,index=len(tape),logical_batch=batch))
    return tape


class WindowReplayScenario(ReplayScenario):
    def __init__(self,reference,tape):
        super().__init__(reference,tape,120)
        self.config=replace(reference.config)
        self.changes=list(reference.changes)
        self.windows=[[x for x in tape if x["logical_batch"]==b] for b in range(self.config.total_batches)]

    def generate_batch(self,batch_id,current_rules,policy_version,semantic_cache=None):
        return self._records(self.windows[batch_id],batch_id,current_rules,policy_version)
