"""Public snapshot preparation using protected native semantics and AHP math."""
from pathlib import Path
from time import perf_counter
import sys,copy,gzip,json,hashlib
import numpy as np
NATIVE=Path(__file__).resolve().parents[1]/'log-source-balanced-review-pilot/source'
sys.path[:0]=[str(NATIVE)]
from src.incremental.policy import PolicyRule,SemanticCache
from src.abac_parser import Constraint
from src.incremental.weighting import _normalize_array,compute_ahp_weights

FEATURES=('coverage','reliability','support','stability','diversity')

def read(path):
    p=Path(path);return json.loads(gzip.decompress(p.read_bytes()) if p.suffix=='.gz' else p.read_bytes())
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def rule(x):
    return PolicyRule(x['rule_id'],tuple((k,frozenset(v)) for k,v in x['subject_conditions']),
        tuple((k,frozenset(v)) for k,v in x['object_conditions']),frozenset(x['actions']),
        tuple(Constraint(**v) for v in x.get('constraints',[])),source=x.get('source','existing'))
def catalogue(public):
    def restore(pop):return {i:{k:frozenset(v) if isinstance(v,list) else v for k,v in attrs.items()} for i,attrs in pop.items()}
    return restore(public['users']),restore(public['objects'])

def extract_public(reference):
    # The mixed historical reference is an input container, never a ranker API.
    # Only these public fields cross this boundary; tests replace every other field.
    return {k:copy.deepcopy(reference[k]) for k in ['users','objects','initial_policy']}

def public_operational(frames):
    return [{k:copy.deepcopy(f[k]) for k in ['batch_id','records','promoted','active','graph_permissions','candidates']} for f in frames]

def prepare(public,frames,events,policies,config,*,check=True):
    started=perf_counter();users,objects=catalogue(public);cache=SemanticCache(maxsize=16)
    records={};promoted={};result=[];counts=dict(candidates=0,gate_excluded=0,empty_pools=0)
    weights,_=compute_ahp_weights(config['candidate']['ahp_pairwise_matrix'])
    initial_policy=public['initial_policy'];before=cache.policy([rule(r) for r in initial_policy],users,objects)
    for b,f in enumerate(frames):
        for r in f['records']:records[r['id']]=r
        for i in f['promoted']:
            assert i not in promoted;promoted[i]=records[i]
        outstanding={tuple(promoted[i]['permission']) for i in f['active']}
        assert set(f['active'])=={i for i,r in promoted.items() if tuple(r['permission']) not in before}
        assert not outstanding&before
        assert set(map(tuple,f['graph_permissions']))=={tuple(r['permission']) for r in promoted.values()}
        first=next((e for e in events if e['batch']==b and e['stage']=='review' and e['candidates']),None)
        initial=next(e for e in events if e['batch']==b and e['stage']=='initial')
        items=[];excluded=[]
        for c in f['candidates']:
            scope=cache.rule(rule(c['rule']),users,objects);new=scope-before;n=len(new);d=len(scope&outstanding)
            assert n==c['new_allow_count'] and abs(c['coverage']-d/max(1,len(outstanding)))<1e-12
            risk=(n-d)/n if n else None
            assert n==0 or abs(c['expansion_ratio']-risk)<1e-12
            if not n or risk>config['max_expansion_risk']:
                excluded.append(dict(candidate_id=c['candidate_id'],reason='redundant' if not n else 'risk_filtered',new_allow_count=n,demand_count=d));continue
            assert c['wsc']==rule(c['rule']).complexity
            items.append(dict(candidate_id=c['candidate_id'],canonical_key=repr(rule(c['rule']).canonical_key),
                new_allow_count=n,demand_count=d,wsc=c['wsc'],
                raw=dict(coverage=d/max(1,len(outstanding)),reliability=1-risk,support=float(c['support']),
                         stability=c['stability'],diversity=c['diversity']),rule=c['rule']))
        if items:
            bounds=initial['normalization']['normalization_bounds'] if initial['normalization']['frozen'] else None
            normalized,resolved=_normalize_array([[c['raw'][k] for k in FEATURES] for c in items],bounds=bounds)
            benefits=normalized@weights
            for c,value,vals in zip(items,benefits,normalized):
                c['ahp_score']=float(value)/(1+c['wsc']);c['ahp_benefit']=float(value)
                c['normalized']=dict(zip(FEATURES,map(float,vals)))
            items.sort(key=lambda c:(-c['ahp_score'],-c['raw']['coverage'],-c['raw']['support'],c['canonical_key']))
            assert first is not None
            assert [c['candidate_id'] for c in items]==[c['candidate_id'] for c in first['candidates']],('native AHP order mismatch',b)
            for c,old in zip(items,first['candidates']):
                assert abs(c['ahp_score']-old['score'])<1e-12
                for k in FEATURES:
                    assert abs(c['raw'][k]-old['raw'][k])<1e-12,(b,c['candidate_id'],k)
                    assert abs(c['normalized'][k]-old['normalized'][k])<1e-12
            assert np.allclose(weights,first['normalization']['weights'],atol=1e-14,rtol=0)
            assert resolved==first['normalization']['normalization_bounds'] or np.array_equal(resolved,first['normalization']['normalization_bounds'])
        else:
            assert first is None;resolved=[];counts['empty_pools']+=1
        counts['candidates']+=len(f['candidates']);counts['gate_excluded']+=len(excluded)
        policy=initial_policy if b==0 else policies[b-1]
        result.append(dict(batch=b,catalogue_sha256=digest({k:public[k] for k in ['users','objects']}),
            policy_sha256=digest(policy),outstanding_count=len(outstanding),outstanding_sha256=digest(sorted(outstanding)),
            pool_sha256=digest(f['candidates']),eligible_sha256=digest(items),
            ahp_bounds=resolved,ahp_weights=list(map(float,weights)),candidates=items,excluded=excluded))
        before=cache.policy([rule(r) for r in policies[b]],users,objects)
    assert len(result)==8
    return result,dict(elapsed_seconds=perf_counter()-started,semantic_cache=cache.info(),**counts)
