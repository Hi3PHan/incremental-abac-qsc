"""Re-evaluate every stored request of a cell under the policy before and after its batch, with the truth label."""
from pathlib import Path
import gzip,json,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'vendor/qsc_v1'))
from src.abac_parser import Constraint
from src.incremental.policy import PolicyRule,evaluate_policy
from src.incremental.models import Decision

def _attrs(e):return {k:(frozenset(v) if isinstance(v,list) else v) for k,v in e.items()}
def _rule(d):return PolicyRule(rule_id=str(d['rule_id']),subject_conditions=tuple((a,frozenset(v)) for a,v in d['subject_conditions']),
  object_conditions=tuple((a,frozenset(v)) for a,v in d['object_conditions']),actions=frozenset(d['actions']),
  constraints=tuple(Constraint(**c) for c in d['constraints']),source=d.get('source','existing'))
def load(cell):
 cell=Path(cell);ref=json.load(gzip.open(cell/'evaluation_reference.json.gz','rt'))
 users={k:_attrs(v) for k,v in ref['users'].items()};objects={k:_attrs(v) for k,v in ref['objects'].items()}
 snaps=[[_rule(r) for r in rs] for rs in json.loads((cell/'batch_policies.json').read_text())]
 truth=[[_rule(r) for r in rs] for rs in ref['ground_truth']];p0=[_rule(r) for r in ref['initial_policy']]
 frames=json.load(gzip.open(cell/'operational_trace.json.gz','rt'))
 return users,objects,p0,snaps,truth,frames
def permits(rules,users,objects,perm):
 s,o,op=perm;return evaluate_policy(rules,users[s],objects[o],op)[0] is Decision.PERMIT
def table(cell):
 """Rows (batch, request id, truth, before, after, logged): before = policy deployed for the batch, after = policy once the batch is processed."""
 users,objects,p0,snaps,truth,frames=load(cell);rows=[]
 for f in frames:
  t=f['batch_id'];before=p0 if t==0 else snaps[t-1];after=snaps[t]
  for r in f['records']:
   p=tuple(r['permission']);rows.append(dict(batch=t,id=r['id'],truth=permits(truth[t],users,objects,p),
    before=permits(before,users,objects,p),after=permits(after,users,objects,p),logged=r['decision']=='Permit'))
 return rows
if __name__=='__main__':
 rows=table(sys.argv[1]);bad=sum(r['before']!=r['logged'] for r in rows)
 print(len(rows),'requests; before != logged decision:',bad)
 for t in range(8):
  b=[r for r in rows if r['batch']==t]
  print(t,'unmet before',sum(r['truth'] and not r['before'] for r in b),'after',sum(r['truth'] and not r['after'] for r in b),'overgrant after',sum(r['after'] and not r['truth'] for r in b))
