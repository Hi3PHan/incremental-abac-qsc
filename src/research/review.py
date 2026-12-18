"""Rank proposals using visible evidence; review truth is an isolated simulator."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from time import perf_counter
from src.incremental.candidates import CandidateConfig
from src.incremental.weighting import WeightCalibrator
from .evaluate import positions
from .model import Label, Observation, Proposal


def apply_proposal(deployed, proposal):
    if proposal.previous and not any(r.key == proposal.previous.key for r in deployed):
        return None  # previous rule was changed earlier in this review queue
    rules = [r for r in deployed if not proposal.previous or r.key != proposal.previous.key]
    if proposal.rule and all(r.key != proposal.rule.key for r in rules):
        rules.append(proposal.rule)
    return tuple(rules)


class ProposalRanker:
    def __init__(self, enabled=True,lam=.5,warmup=3,consistency_threshold=.1):
        self.enabled = enabled
        cfg = CandidateConfig()
        self.calibrator = WeightCalibrator('ewm_ahp', cfg.ahp_pairwise_matrix,
            lam=lam, criterion_types=('benefit',)*5, warmup_batches=warmup,
            consistency_threshold=consistency_threshold)

    def rank(self, proposals, deployed, evaluator, store, now):
        current = evaluator.policy(deployed)
        rows = []
        kept = []
        for proposal in proposals:
            replacement = apply_proposal(deployed, proposal)
            if replacement is None: continue
            after = evaluator.policy(replacement)
            added, removed = after & ~current, current & ~after
            change = added | removed
            if not change: continue
            visible = [o for p, o in store.observed.items() if change & (1 << evaluator.index(p))]
            labelled = [o for p, o in store.confirmed.items() if change & (1 << evaluator.index(p))]
            correct = sum((o.confirmed_label == Label.PERMIT and bool(added & (1 << evaluator.index(o.permission))))
                          or (o.confirmed_label == Label.DENY and bool(removed & (1 << evaluator.index(o.permission))))
                          for o in labelled)
            rows.append([len(visible), correct/len(labelled) if labelled else 0,
                         len(labelled), len({o.timestamp for o in visible}),
                         len({o.permission[0] for o in visible})+len({o.permission[1] for o in visible})])
            kept.append(proposal)
        if not kept: return [], {}
        if self.enabled:
            scores, _, details = self.calibrator.score(rows, now-1)
            scores = [float(s)/(1+(p.rule.wsc if p.rule else p.previous.wsc)) for p,s in zip(kept,scores)]
        else:
            scores = [float(r[0]) for r in rows]; details = {'mode':'observed_coverage'}
        return [p for _,p in sorted(zip(scores,kept), key=lambda sp:(-sp[0],repr(sp[1].key)))], details


class SimulatedReviewer:
    """Full-delta oracle: costs are calls/checks, not claimed human minutes."""
    def __init__(self, truth):
        self.truth = truth

    def review(self, before, after):
        added, removed = after & ~before, before & ~after
        mistakes = (added & ~self.truth) | (removed & self.truth)
        witness = next(positions(mistakes), None)
        return witness is None, witness, (added | removed).bit_count()


@dataclass
class ReviewMemory:
    ttl: int = 2
    cache: dict = None
    negative: dict = None
    reviewed_scopes: set = None

    def __post_init__(self):
        if self.ttl < 1: raise ValueError('TTL must be positive')
        self.cache = {} if self.cache is None else self.cache
        self.negative = {} if self.negative is None else self.negative
        self.reviewed_scopes = set() if self.reviewed_scopes is None else self.reviewed_scopes

    def expire(self, now, version):
        self.cache = {k:v for k,v in self.cache.items() if v['expires'] > now and v['version'] == version}
        self.negative = {k:v for k,v in self.negative.items() if v['expires'] > now and v['version'] == version}


def review_proposals(proposals, deployed, evaluator, reviewer, memory, batch, *, top_k=10,
                     feedback=True, reuse=True):
    start = perf_counter(); version=evaluator.catalogue.graph_version
    memory.expire(batch, version)
    calls=skips=reused=checks=approved=repeated=0; witnesses=[]; trace=[]
    for proposal in proposals:
        if calls >= top_k: break
        replacement=apply_proposal(deployed,proposal)
        if replacement is None: skips+=1; continue
        before=evaluator.policy(deployed); after=evaluator.policy(replacement)
        added,removed=after & ~before,before & ~after
        if not (added | removed): skips+=1; continue
        if feedback and any(added & (1 << i) for i in memory.negative):
            skips+=1; continue
        # Removal validity depends on overlapping deployed rules, so cache scope
        # includes the exact before/after permission delta as well as graph version.
        key=(proposal.key, added, removed)
        cached=memory.cache.get(key) if reuse else None
        if cached:
            accepted=cached['accepted']; witness=cached['witness']; reused+=1
        else:
            scope=(version,key)
            repeated+=scope in memory.reviewed_scopes
            memory.reviewed_scopes.add(scope)
            accepted,witness,cost=reviewer.review(before,after); calls+=1; checks+=cost
            memory.cache[key]=dict(accepted=accepted,witness=witness,version=version,expires=batch+memory.ttl)
        scope_id=hashlib.sha256((repr(proposal.key)+hex(added)+hex(removed)+version).encode()).hexdigest()
        trace.append(dict(operation=proposal.operation,scope_sha256=scope_id,accepted=accepted,reused=bool(cached),
                          added=added.bit_count(),removed=removed.bit_count(),
                          witness=evaluator.permission(witness) if witness is not None else None))
        if accepted:
            deployed=replacement; approved+=1
        elif witness is not None:
            label=Label.PERMIT if reviewer.truth & (1 << witness) else Label.DENY
            if label == Label.DENY:
                memory.negative[witness]=dict(version=version,expires=batch+memory.ttl)
            if feedback:
                witnesses.append(Observation(evaluator.permission(witness), Label.DENY, label,
                                             batch,version,'simulated_reviewer'))
    return deployed,witnesses,dict(review_seconds=perf_counter()-start,review_calls=calls,
                                  review_checks=checks,review_skips=skips,review_reused=reused,
                                  review_approved=approved,review_repeated=repeated,review_trace=trace)


def compact(deployed, evaluator):
    kept=[]
    for rule in sorted(deployed,key=lambda r:(r.wsc,repr(r.key))):
        meaning=evaluator.rule(rule)
        if any(meaning & ~evaluator.rule(other) == 0 for other in kept): continue
        kept=[other for other in kept if evaluator.rule(other) & ~meaning != 0]
        kept.append(rule)
    return tuple(kept)
