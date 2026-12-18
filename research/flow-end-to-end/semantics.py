"""Independent Cartesian authorization semantics; no mining/reviewer imports."""
from functools import lru_cache
import json

def semantics_factory(users, objects):
 def attrmatch(actual, allowed):
  if actual is None:return False
  return bool(set(actual)&set(allowed)) if isinstance(actual,(list,tuple,set,frozenset)) else actual in allowed
 def constraint(c,u,o):
  a,b=u.get(c['u_attr']),o.get(c['r_attr'])
  if a is None or b is None:return False
  op=c['op'];seq=lambda v:set(v) if isinstance(v,(list,tuple,set,frozenset)) else {v}
  if op=='eq':return a==b
  if op=='contains':return b in seq(a)
  if op=='elem_of':return a in seq(b)
  if op=='superset':return seq(a)>=seq(b)
  raise ValueError('Unknown relationship')
 @lru_cache(maxsize=512)
 def one(key):
  r=json.loads(key)
  us=[(i,u) for i,u in users.items() if all(attrmatch(u.get(k),v) for k,v in r['subject_conditions'])]
  obs=[(i,o) for i,o in objects.items() if all(attrmatch(o.get(k),v) for k,v in r['object_conditions'])]
  return frozenset((i,j,a) for i,u in us for j,o in obs if all(constraint(c,u,o) for c in r.get('constraints',[])) for a in r['actions'])
 def policy(rs):
  out=set()
  for r in rs:
   key=json.dumps({k:r.get(k,[]) for k in ('subject_conditions','object_conditions','actions','constraints')},sort_keys=True)
   out.update(one(key))
  return out
 return policy
