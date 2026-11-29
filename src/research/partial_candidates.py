"""Bounded VT-inspired ORAL2 search over incomplete, confirmed evidence.

This is a project algorithm, not a replication of the FPS greedy algorithm.
UNKNOWN coverage is bounded, never converted to negative training labels.
"""
from __future__ import annotations

from time import perf_counter
from .dtrm import DTRMMiner
from .dtrm_rules import canonical_rule
from .evaluate import positions
from .model import Atom
from .review import compact


class PartialReBACMiner(DTRMMiner):
    implementation='project_vt_inspired_beam_v1'

    def __init__(self,catalogue,*,max_unknown_fraction=.8,beam_width=12,max_atoms=4,
                 max_expansions=100000,min_support=2,identity_fallback=True,**kwargs):
        if catalogue.language!='ORAL2':raise ValueError('partial ReBAC search requires ORAL2')
        if 'complete_acl' in kwargs:raise ValueError('partial miner cannot receive a complete ACL flag')
        if not 0<=max_unknown_fraction<1:raise ValueError('max_unknown_fraction must be in [0,1)')
        if any(type(v) is not int or v<1 for v in [beam_width,max_atoms,max_expansions,min_support]):
            raise ValueError('search bounds must be positive integers')
        super().__init__(catalogue,complete_acl=False,**kwargs)
        self.alpha=max_unknown_fraction;self.beam_width=beam_width;self.max_atoms=max_atoms
        self.max_expansions=max_expansions;self.min_support=min_support
        self.identity_fallback=identity_fallback

    def _mine(self):
        start=perf_counter();e=self.evaluator;positive,negative=self.store.bits(e,False)
        rules=[];expansions=0;exhausted=False;features_total=0;fallbacks=0
        dictionaries={}
        for (st,rt,action),domain in self._partitions().items():
            pp=e.project_action(positive,action)&domain;nn=e.project_action(negative,action)&domain
            if not pp:continue
            key=(st,rt)
            if key not in dictionaries:
                features=self._generate_features(e,st,rt,domain)
                # Only equivalent on the entire public domain, not just labelled rows.
                unique={}
                for atom in features:
                    bits=e.atom_pairs(atom)&domain
                    if not bits or bits==domain:continue
                    old=unique.get(bits)
                    if old is None or (canonical_rule([atom],[], 'ORAL2').wsc,atom.key)<(
                            canonical_rule([old],[], 'ORAL2').wsc,old.key):unique[bits]=atom
                dictionaries[key]=sorted(((atom,bits) for bits,atom in unique.items()),key=lambda v:v[0].key)
                features_total+=len(unique)
            pool=dictionaries[key];base=self._type_atoms(st,rt);remaining=pp
            while remaining and not exhausted:
                seed=next(positions(remaining));seed_bit=1<<seed
                candidates=[(a,b) for a,b in pool if b&seed_bit]
                best=None;beam=[((),domain,-1)];seen={domain:0}
                for depth in range(self.max_atoms+1):
                    following=[]
                    for atoms,bits,last in beam:
                        support=(bits&pp).bit_count();denies=(bits&nn).bit_count()
                        unknown=(bits&~(pp|nn)).bit_count()/bits.bit_count()
                        rule=canonical_rule([*base,*atoms],{action},'ORAL2')
                        # Partial positive observations alone must not create an
                        # unconditional type/action grant.
                        constrained=bool(atoms) or not (bits&~pp)
                        if constrained and not denies and unknown<=self.alpha and support>=self.min_support:
                            score=((bits&remaining).bit_count()/max(1,rule.wsc),-rule.wsc,-unknown)
                            if best is None or score>best[0]:best=(score,rule,bits)
                            continue # a refinement cannot improve this support/WSC score
                        if depth==self.max_atoms:continue
                        for i in range(last+1,len(candidates)):
                            atom,mask=candidates[i];new=bits&mask
                            if new==bits:continue
                            expansions+=1
                            if expansions>self.max_expansions:exhausted=True;break
                            new_atoms=atoms+(atom,)
                            cost=canonical_rule([*base,*new_atoms],{action},'ORAL2').wsc
                            if seen.get(new,float('inf'))<=cost:continue
                            seen[new]=cost
                            p=(new&pp).bit_count();n=(new&nn).bit_count()
                            u=(new&~(pp|nn)).bit_count()/new.bit_count()
                            rank=(n/max(1,p+n),max(0,u-self.alpha),-((new&remaining).bit_count()/max(1,cost)),cost,
                                  tuple(a.key for a in new_atoms))
                            following.append((rank,new_atoms,new,i))
                        if exhausted:break
                    if exhausted or not following:break
                    beam=[(atoms,bits,last) for _,atoms,bits,last in sorted(following)[:self.beam_width]]
                if best is not None:
                    rules.append(best[1]);remaining &= ~best[2]
                elif self.identity_fallback and not exhausted:
                    s=e.users[seed//len(e.resources)];r=e.resources[seed%len(e.resources)]
                    rule=canonical_rule([*base,Atom('subject','id','in',(s,)),Atom('resource','id','in',(r,))],{action},'ORAL2')
                    rules.append(rule);fallbacks+=1;remaining &= ~seed_bit
                else:remaining &= ~seed_bit
            if exhausted:break
        merged={}
        for rule in rules:merged.setdefault(rule.atoms,set()).update(rule.actions)
        self.rules=compact(tuple(canonical_rule(atoms,actions,'ORAL2') for atoms,actions in merged.items()),e)
        predicted=e.policy(self.rules)
        if predicted&negative:raise ValueError('candidate search violated a confirmed DENY')
        self.stats=dict(implementation=self.implementation,status='search_budget_exhausted' if exhausted else 'completed',
                        mining_seconds=perf_counter()-start,feature_count=features_total,expansions=expansions,
                        identity_fallbacks=fallbacks,positive_labels=positive.bit_count(),negative_labels=negative.bit_count(),
                        unrecovered_training_permissions=(positive&~predicted).bit_count(),
                        confirmed_negative_violations=0,max_unknown_fraction=self.alpha)
        return self.rules
