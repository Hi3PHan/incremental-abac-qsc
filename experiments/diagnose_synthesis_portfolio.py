"""Post-holdout descriptive diagnostic of shared portfolio errors, no fitting."""
import json
from pathlib import Path
import sys
from collections import defaultdict
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.research.evaluate import Evaluator
from src.research.io import rule_from_json
from src.research.log_adapter import load_catalogue,file_hash
from src.research.generalization_protocol import stats
from experiments.evaluate_relational_population_transfer import rebind_guards
OUT=ROOT/'outputs/research/typed_rule_synthesis_2026-10-09_v2'


def main():
    models=json.loads((OUT/'models.lock.json').read_text());entries=json.loads((OUT/'holdout_manifest.lock.json').read_text());sources={};rows=[]
    for entry in entries:
        folder=OUT/'fresh_test'/entry['id'];graph=load_catalogue(folder/'graph.json');e=Evaluator(graph)
        truth=e.policy(tuple(rule_from_json(r) for r in json.loads((folder/'reference.json').read_text())['rules']))
        for m in models:
            if m['family']!=entry['family'] or m['method']!='TRS':continue
            if m['graph'] not in sources:sources[m['graph']]=load_catalogue(m['graph'])
            hs=json.loads((Path(m['policy']).parent/'hypotheses.json').read_text())
            predictions=[e.policy(rebind_guards(tuple(rule_from_json(r) for r in h),sources[m['graph']],graph)) for h in hs]
            unanimous=e.all_bits;union=0
            for p in predictions:unanimous&=p;union|=p
            best=predictions[0];fp=best&~truth;fn=truth&~best
            shared_fp=unanimous&~truth;shared_fn=truth&~union
            rows.append(dict(family=m['family'],scenario=m['scenario'],seed=m['seed'],strategy=m['strategy'],budget=m['budget'],population=entry['id'],hypotheses=len(hs),fp=fp.bit_count(),fn=fn.bit_count(),shared_fp=shared_fp.bit_count(),shared_fn=shared_fn.bit_count(),
                fraction_fp_unanimous=shared_fp.bit_count()/fp.bit_count() if fp else None,
                fraction_fn_unanimous=shared_fn.bit_count()/fn.bit_count() if fn else None))
    groups=defaultdict(list)
    for r in rows:groups[(r['family'],r['scenario'],r['strategy'],r['budget'],r['population'])].append(r)
    summary=[dict(zip(['family','scenario','strategy','budget','population'],key),**{k:stats([r[k] for r in group]) for k in ['fraction_fp_unanimous','fraction_fn_unanimous','shared_fp','shared_fn']}) for key,group in sorted(groups.items())]
    (OUT/'portfolio_error_diagnostic.json').write_text(json.dumps(dict(description='Post-holdout descriptive analysis only; no model/query selection. Target agreement does not prove agreement on the source query pool.',models_sha256=file_hash(OUT/'models.lock.json'),rows=rows,summary=summary),indent=2)+'\n')
    for r in summary:
        if r['population'].endswith('standard') and r['scenario']=='random_05' and r['strategy']=='disagreement':print(r)

if __name__=='__main__':main()
