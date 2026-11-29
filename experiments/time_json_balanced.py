"""Separate function-level timing; never used to select a mining profile."""
from collections import Counter
from dataclasses import replace
import hashlib
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.evaluate_json_balanced import inputs
from src.incremental import pipeline
from src.incremental.evolution import EvolutionConfig
from src.incremental.json_improvements import pipeline_for_profile
from src.incremental.json_mining import JsonEvolutionScenario,JsonIncrementalExperiment,read_document,split_policy,write_json


def main():
    study=ROOT/'outputs/json_balanced_20261024';out=study/'timing_profile'
    out.mkdir(exist_ok=True);data=inputs(out)
    base,targets=split_policy(data['coverage'],42)
    cover=set().union(*(g['coverage'] for g in base))
    results=[]
    for profile in ['evidence-v2',*read_document(study/'selection.json')['selected']]:
        times=Counter();calls=Counter();verified=0
        def timed(name,function):
            def wrapper(*args,**kwargs):
                start=perf_counter()
                try:return function(*args,**kwargs)
                finally:times[name]+=perf_counter()-start;calls[name]+=1
            return wrapper
        for cid,ctx in data['contexts'].items():
            scenario=JsonEvolutionScenario(data['catalogue'],cid,cover,targets,ctx,
                EvolutionConfig(seed=42,total_batches=8,requests_per_batch=120))
            experiment=JsonIncrementalExperiment(scenario,pipeline_for_profile(profile,scenario.users,scenario.objects),
                                               profile=profile,trace_details=False)
            original_generate=pipeline.generate_candidates
            generation_calls=[0]
            def generation(*args,**kwargs):
                name='candidate_local' if generation_calls[0]%2==0 else 'candidate_global_verification'
                generation_calls[0]+=1
                return timed(name,original_generate)(*args,**kwargs)
            with patch.object(pipeline,'compact_semantically_subsumed',timed('compaction',pipeline.compact_semantically_subsumed)), \
                 patch.object(pipeline,'compact_semantically_covered',timed('compaction',pipeline.compact_semantically_covered)), \
                 patch.object(pipeline,'generate_candidates',generation), \
                 patch.object(experiment.triage,'process',timed('triage',experiment.triage.process)), \
                 patch.object(experiment.evidence_gate,'process',timed('gate',experiment.evidence_gate.process)):
                result=experiment.run()
            reference=study/'development'/f'seed_42/{cid}/{profile}/local'
            expected={tuple(q) for q in read_document(reference/'permissions.json')}
            if experiment.snapshots[-1]!=expected:raise RuntimeError('timing instrumentation changed decisions')
            expected_batches=read_document(reference/'batches.json')
            if [(b.reviewed,b.approved) for b in result.batches]!=[(b['reviewed'],b['approved']) for b in expected_batches]:
                raise RuntimeError('timing instrumentation changed reviews')
            verified+=1
        results.append(dict(profile=profile,seconds=dict(times),calls=dict(calls),verified_contexts=verified))
    write_json(out/'results.json',dict(seed=42,batches=8,requests=120,preprocessing_seconds=data['preprocessing_seconds'],
        rows=results,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        limitation='Supplementary function timing under concurrent study load; no runtime speedup claim.'))
    print(results)


if __name__=='__main__':main()
