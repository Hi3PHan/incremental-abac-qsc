"""Whole-log K-LOG (ticket #27): k and the filter background are taken over the whole accumulated log.

klog.py is imported unchanged and keeps its per-operation behaviour for the old arms. Differences from klog.mine:
  1. One clustering per phase over the pooled rows of all operations (operation as an extra clustering column),
     k in [k_min, k_max] by silhouette, instead of one clustering per operation.
  2. Algorithm 1-2 frequency differences compare each cluster with all rows of the accumulated log
     (positives and negatives, all operations), instead of the rows of one operation.
  A cluster is split by operation when it is turned into rules, because a rule here carries one action.
Everything else (thresholds 0.25, pruning, refinement, quality, ranking) is klog.py's code.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import klog
from klog import Parameters, Rule, match_predicates  # noqa: F401  (worker namespace)


class WholeLog(klog.OperationLog):
    def __init__(self, rows, actions, relation_pairs, parameters):
        super().__init__(rows, relation_pairs, parameters)   # background = every row of the log
        codes = {a: i + 1 for i, a in enumerate(sorted(set(actions)))}
        self.actions = np.asarray(actions)
        self.clustered = np.concatenate((rows, np.array([[codes[a]] for a in actions], dtype=rows.dtype)), axis=1)

    def extract(self, indices):
        if not len(indices):
            return (), None
        labels, k, silhouette = klog.cluster_rows(self.clustered[indices], self.parameters)
        rules = set()
        for c in range(k):
            members = indices[labels == c]
            for action in sorted(set(self.actions[members])):
                rules.add(self.extract_rule(action, members[self.actions[members] == action]))
        return tuple(sorted(rules, key=lambda r: r.key)), dict(k=k, silhouette=silhouette, rows=len(indices))


class WholeLogTrainingLog(klog.TrainingLog):
    def __init__(self, positives, negatives, positive_actions, negative_actions, relation_pairs, parameters):
        super().__init__(positives, negatives, positive_actions, negative_actions, relation_pairs, parameters)
        self.world = WholeLog(self.rows, self.actions, relation_pairs, parameters)

    def extract(self, mask, phase, audit):
        indices = np.array([i for i in range(len(self.rows)) if mask >> i & 1], dtype=int)
        # Operations that never occur among the positives get no rules, as in klog.py.
        indices = indices[np.isin(self.actions[indices], list(self.operations))]
        patterns, stats = self.world.extract(indices)
        if stats is not None:
            audit['clustering'].append(dict(phase=phase, action='*', **stats))
        return set(patterns)


def mine(positives, negatives, positive_actions, negative_actions, relation_pairs, parameters):
    """Same loop as klog.mine, with the whole-log training log."""
    if len(positives) != len(positive_actions) or len(negatives) != len(negative_actions):
        raise ValueError('Log rows and operations must align')
    audit = dict(clustering=[], extracted=0, pruned=0, refinement=[])
    if not len(positives):
        return [], audit
    log = WholeLogTrainingLog(positives, negatives, positive_actions, negative_actions, relation_pairs, parameters)
    initial = log.extract(log.positive_mask, 'permit', audit)
    policy = log.prune(initial)
    audit.update(extracted=len(initial), pruned=len(initial) - len(policy))
    quality = log.quality(policy)
    while True:
        fn = log.positive_mask & ~log.policy_cover(policy)
        proposed = log.refine(policy, log.extract(fn, 'fn', audit), false_positives=False)
        fp = log.policy_cover(proposed) & ~log.positive_mask
        proposed = log.refine(proposed, log.extract(fp, 'fp', audit), false_positives=True)
        proposed = log.prune(proposed)
        candidate_quality = log.quality(proposed)
        audit['refinement'].append(dict(fn=fn.bit_count(), fp=fp.bit_count(), quality=candidate_quality,
                                        accepted=candidate_quality > quality))
        if candidate_quality <= quality:
            break
        policy, quality = proposed, candidate_quality
    ranked = sorted(((log.quality({rule}), rule) for rule in policy), key=lambda x: (-x[0], x[1].key))
    audit['quality'] = quality
    return ranked, audit
