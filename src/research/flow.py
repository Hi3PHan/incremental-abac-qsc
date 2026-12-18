"""Live fit/update/propose/review API. This module never accepts oracle truth."""
from .evaluate import positions
from .miners import BottomUpMiner,IyerPatternMiner
from .dtrm import DTRMMiner
from .model import Label,Observation
from .review import ProposalRanker,ReviewMemory,apply_proposal,compact


class ResearchFlow:
    def __init__(self,catalogue,*,backend='bottomup',complete_acl=False,path_length=None,
                 ranking=True,ttl=2,reuse=True,compaction=True,legacy_cap=False):
        if backend not in {'bottomup','iyer','dtrm'}:
            raise ValueError(f'unknown mining backend: {backend}')
        if backend=='iyer':
            self.miner=IyerPatternMiner(catalogue,max_length=path_length or 4,complete_acl=complete_acl)
        elif backend=='dtrm':
            if legacy_cap:raise ValueError('legacy 2+2 cap is a bottomup ablation, not a DTRM configuration')
            self.miner=DTRMMiner(catalogue,path_limit=path_length or 3,complete_acl=complete_acl)
        else:
            self.miner=BottomUpMiner(catalogue,path_limit=path_length or 3,complete_acl=complete_acl,legacy_cap=legacy_cap)
        self.deployed=();self.ranker=ProposalRanker(ranking);self.memory=ReviewMemory(ttl)
        self.miner.store.review_ttl=ttl
        self.reuse=reuse;self.compaction=compaction;self.now=0;self.ranking_details={}
        self.review_reused=0

    def fit(self,observations,now=0):
        self.now=now
        if isinstance(self.miner,DTRMMiner):self.miner.reviewed_rules=self.deployed
        return self.miner.fit(observations,now)

    def update(self,observations,catalogue=None,now=0,changed_fields=()):
        if now<self.now:raise ValueError('snapshot time must not move backwards')
        self.now=now;c=catalogue or self.miner.evaluator.catalogue
        self.miner.store.expire(now,c.graph_version,self.memory.ttl)
        self.memory.expire(now,c.graph_version)
        if isinstance(self.miner,DTRMMiner):self.miner.reviewed_rules=self.deployed
        return self.miner.update(observations,catalogue,now,changed_fields)

    def propose(self,top_k=10):
        e=self.miner.evaluator;self.memory.expire(self.now,e.catalogue.graph_version)
        proposals=self.miner.propose(self.deployed);kept=[]
        for p in proposals:
            replacement=apply_proposal(self.deployed,p)
            if replacement is None:continue
            before=e.policy(self.deployed);after=e.policy(replacement);added=after & ~before;removed=before & ~after
            cached=self.memory.cache.get((p.key,added,removed)) if self.reuse else None
            if cached:
                self.review_reused+=1
                if cached['accepted']:self.deployed=replacement
                continue
            if any(added & (1<<i) for i in self.memory.negative):continue
            kept.append(p)
        ranked,self.ranking_details=self.ranker.rank(kept,self.deployed,e,self.miner.store,self.now)
        return ranked[:top_k]

    def review(self,proposal,*,accepted,graph_version,witness=None,confirmed_label=Label.UNKNOWN):
        e=self.miner.evaluator
        if graph_version!=e.catalogue.graph_version:raise ValueError('review belongs to a stale graph snapshot')
        replacement=apply_proposal(self.deployed,proposal)
        if replacement is None:raise ValueError('review proposal is stale after an earlier policy change')
        before=e.policy(self.deployed);after=e.policy(replacement);added=after & ~before;removed=before & ~after
        index=e.index(witness) if witness is not None else None
        if index is not None and not ((added|removed)&(1<<index)):
            raise ValueError('counterexample lies outside proposal permission delta')
        if index is not None and confirmed_label==Label.UNKNOWN:
            raise ValueError('counterexample requires a confirmed label')
        if accepted and index is not None:raise ValueError('accepted review cannot contain a counterexample')
        self.memory.cache[(proposal.key,added,removed)]=dict(accepted=accepted,witness=index,
            version=graph_version,expires=self.now+self.memory.ttl)
        if accepted:
            self.deployed=compact(replacement,e) if self.compaction else replacement
        elif index is not None:
            if confirmed_label==Label.DENY:self.memory.negative[index]=dict(version=graph_version,expires=self.now+self.memory.ttl)
            self.miner.store.update([Observation(witness,Label.UNKNOWN,confirmed_label,self.now,graph_version,'confirmed_review')],self.now)
            if isinstance(self.miner,DTRMMiner):self.miner.reviewed_rules=self.deployed
            self.miner._mine()
        return self.deployed
