"""Post-run audits and bias diagnostics; never select or change test models."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.research.log_adapter import load_catalogue,read_log,scoped_observations,file_hash
from src.research.model import Label
from src.research.typed_rule_synthesis import TypedFeatureCache,DEFAULTS
from src.research.evaluate import encode,positions
from src.research.generalization_protocol import stats

OUT=ROOT/'outputs/research/typed_rule_synthesis_2026-10-09_v2'


def exact_depth3_capacity(matrix,labels):
    """Existence on labelled rows only: empirical aliases can safely be grouped
    for this expressibility diagnostic, not for learning transferable structure.
    No candidate-count/expansion cap. Stop once all non-colliding positives cover.
    """
    domain=(1<<len(labels))-1;p=encode(labels);n=domain^p
    signatures=[np.packbits(row,bitorder='little').tobytes() for row in matrix]
    ns={s for s,label in zip(signatures,labels) if not label}
    unavoidable=encode([bool(label and s in ns) for s,label in zip(signatures,labels)])
    goal=p&~unavoidable
    if not n:return p,0,0
    literal_masks=set()
    for j in range(matrix.shape[1]):
        bits=encode(matrix[:,j]);literal_masks.update([bits,domain^bits])
    masks=sorted((m for m in literal_masks if m&p and m!=domain),key=lambda m:((m&n).bit_count(),-(m&p).bit_count(),m))
    covered=0;expansions=0
    for m in masks:
        expansions+=1
        if not m&n:covered|=m&p
    if covered==goal:return covered,unavoidable.bit_count(),expansions
    pairs=[]
    for i,m in enumerate(masks):
        for j in range(i+1,len(masks)):
            expansions+=1;pair=m&masks[j]
            if not pair&p&~covered:continue
            if not pair&n:covered|=pair&p
            else:pairs.append((pair,j+1))
        if covered==goal:return covered,unavoidable.bit_count(),expansions
    for pair,start in pairs:
        if not pair&p&~covered:continue
        for third in masks[start:]:
            expansions+=1;mask=pair&third
            if mask&p&~covered and not mask&n:covered|=mask&p
        if covered==goal:break
    return covered,unavoidable.bit_count(),expansions


def main():
    global OUT
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=OUT);parser.add_argument('--bias-only',action='store_true');parser.add_argument('--final-only',action='store_true');args=parser.parse_args();OUT=args.output.resolve()
    models=json.loads((OUT/'models.lock.json').read_text());protocol=json.loads((OUT/'protocol.lock.json').read_text())
    caches={};diagnostics=[];matched=[]
    if args.final_only:
        cache=json.loads((OUT/'bias_cache_provenance.json').read_text())
        if cache['models_sha256']!=file_hash(OUT/'models.lock.json') or cache['bias_sha256']!=file_hash(OUT/'bias_capacity_diagnostics.json') or cache['matched_sha256']!=file_hash(OUT/'matched_input_audit.json'):raise ValueError('bias cache changed')
        diagnostics=json.loads((OUT/'bias_capacity_diagnostics.json').read_text());matched=json.loads((OUT/'matched_input_audit.json').read_text())
    for m in ([] if args.final_only else models):
        if m['method']!='TRS':continue
        if m['graph'] not in caches:
            g=load_catalogue(m['graph']);caches[m['graph']]=(g,TypedFeatureCache(g))
        g,cache=caches[m['graph']];obs,_=scoped_observations(read_log(m['train_log']),g,as_of=0,policy_epoch='0');groups=defaultdict(list)
        for o in obs:
            s,r,a=o.permission
            if o.confirmed_label!=Label.UNKNOWN:groups[(g.users[s]['__type__'],g.resources[r]['__type__'],a)].append(o)
        parts=[];total=0;depth_fn=0;start=perf_counter()
        for k,rows in sorted(groups.items()):
            if not any(o.confirmed_label==Label.PERMIT for o in rows):continue
            atoms,matrix=cache.matrix(k,rows,DEFAULTS);labels=np.array([o.confirmed_label==Label.PERMIT for o in rows],dtype=np.uint8)
            signatures=[np.packbits(row,bitorder='little').tobytes() for row in matrix];negative={s for s,l in zip(signatures,labels) if not l}
            floor=sum(s in negative for s,l in zip(signatures,labels) if l);total+=floor
            part=dict(partition=k,positive_rows=int(labels.sum()),features=len(atoms),any_boolean_formula_unavoidable_fn=floor)
            if m['seed']==protocol['seeds'][0] and protocol['bounds']['max_body']==3:
                covered,collision,exp=exact_depth3_capacity(matrix,labels)
                part.update(exact_depth3_unavoidable_fn=int(labels.sum())-covered.bit_count(),diagnostic_expansions=exp)
                depth_fn+=part['exact_depth3_unavoidable_fn']
                if collision!=floor:raise ValueError('collision diagnostic disagreement')
            parts.append(part)
        item=dict(family=m['family'],scenario=m['scenario'],seed=m['seed'],strategy=m['strategy'],budget=m['budget'],
            observed_permits=m['training']['tp']+m['training']['fn'],actual_fn=m['training']['fn'],
            any_boolean_formula_unavoidable_fn=total,partitions=parts,seconds=perf_counter()-start)
        if m['seed']==protocol['seeds'][0] and protocol['bounds']['max_body']==3:
            item.update(exact_depth3_unavoidable_fn=depth_fn,additional_fn_due_to_search_or_solver=m['training']['fn']-depth_fn)
            if item['additional_fn_due_to_search_or_solver']<0:raise ValueError('capacity smaller than actual learned coverage')
        diagnostics.append(item)
        peers=[x for x in models if x['family']==m['family'] and x['scenario']==m['scenario'] and x['seed']==m['seed'] and x['strategy']==m['strategy'] and x['budget']==m['budget']]
        def canonical_rows(path):
            observed,_=scoped_observations(read_log(path),g,as_of=0,policy_epoch='0')
            return tuple(sorted((o.permission,o.confirmed_label.value) for o in observed))
        rows=canonical_rows(m['train_log']);same=all(canonical_rows(x['train_log'])==rows for x in peers)
        if not same:raise ValueError('methods trained on different labels')
        matrix_checks={}
        for a,b in [('A','B'),('A_IDfree','B_IDfree')]:
            pair=[next((x for x in peers if x['method']==method),None) for method in [a,b]]
            if not all(pair):continue
            reports=[json.loads((Path(x['policy']).parent/'report.json').read_text()) for x in pair]
            signatures=[[(p['partition'],p['dictionary_sha256'],p['matrix_sha256']) for p in r['partitions']] for r in reports]
            if signatures[0]!=signatures[1]:raise ValueError('A/B column mismatch')
            matrix_checks[a+'/'+b]=True
        matched.append(dict(family=m['family'],scenario=m['scenario'],seed=m['seed'],strategy=m['strategy'],budget=m['budget'],methods=sorted(x['method'] for x in peers),same_observations=True,matrix_checks=matrix_checks))
        print(json.dumps({k:v for k,v in item.items() if k not in ['partitions']}),flush=True)
    # Both query strategies start from exactly the same initial observations.
    for family in protocol['families']:
        for scenario in protocol['scenarios']:
            for seed in protocol['seeds']:
                paths=[OUT/'timelines'/family/scenario/f'seed_{seed}'/strategy/'budget_000/train.jsonl' for strategy in protocol['strategies']]
                if file_hash(paths[0])!=file_hash(paths[1]):raise ValueError('query strategies differ at budget zero')
    write=lambda name,data:(OUT/name).write_text(json.dumps(data,indent=2)+'\n')
    write('bias_capacity_diagnostics.json',diagnostics);write('matched_input_audit.json',matched)
    write('bias_cache_provenance.json',dict(models_sha256=file_hash(OUT/'models.lock.json'),bias_sha256=file_hash(OUT/'bias_capacity_diagnostics.json'),matched_sha256=file_hash(OUT/'matched_input_audit.json')))
    if args.bias_only:return
    results=json.loads((OUT/'results.json').read_text());groups=defaultdict(list)
    for r in results:
        if r['scope']=='universe':groups[(r['family'],r['scenario'],r['method'],r['strategy'],r['budget'])].append(r)
    gate=[]
    for key,rows in sorted(groups.items()):
        quality=all(r['precision'] is not None and r['precision']>=.9 and r['recall'] is not None and r['recall']>=.9 for r in rows)
        completed=all(r['learner_status']=='completed' for r in rows)
        gate.append(dict(zip(['family','scenario','method','strategy','budget'],key),quality_gate=quality,
            train_completed=completed,eligible=quality and completed,evaluations=len(rows),
            worst_precision=min(r['precision'] for r in rows if r['precision'] is not None) if any(r['precision'] is not None for r in rows) else None,
            worst_recall=min(r['recall'] for r in rows if r['recall'] is not None)))
    write('quality_gate.json',gate)
    index={(r['family'],r['scenario'],r['method'],r['strategy'],r['seed'],r['population']):r for r in results if r['scope']=='universe' and r['budget']==200}
    paired=[]
    for f in protocol['families']:
        for scenario in protocol['scenarios']:
            for method in ['TRS','A','B','A_IDfree','B_IDfree']:
                differences=[]
                for seed in protocol['seeds']:
                    for pop in [p['id'] for p in protocol['holdouts'] if p['family']==f]:
                        random=index[(f,scenario,method,'random',seed,pop)];directed=index[(f,scenario,method,'disagreement',seed,pop)]
                        differences.append(dict(seed=seed,population=pop,
                            precision_delta=None if random['precision'] is None or directed['precision'] is None else directed['precision']-random['precision'],
                            recall_delta=directed['recall']-random['recall'],fp_delta=directed['fp']-random['fp'],fn_delta=directed['fn']-random['fn']))
                paired.append(dict(family=f,scenario=scenario,method=method,rows=differences,
                    description='paired seed/population differences; not independent samples across populations',
                    recall_wins=sum(d['recall_delta']>1e-12 for d in differences),recall_losses=sum(d['recall_delta'] < -1e-12 for d in differences)))
    write('paired_query_comparison.json',paired)
    # Reconcile per-model/population FP/FN partition ledger with universe rows.
    ledger=json.loads((OUT/'error_partitions.json').read_text());errors=Counter()
    keys=['family','scenario','method','strategy','budget','seed','population']
    for x in ledger:errors[(tuple(x[k] for k in keys),x['error'])]+=x['count']
    for r in results:
        if r['scope']=='universe':
            for error in ['fp','fn']:
                if errors[(tuple(r[k] for k in keys),error)]!=r[error]:raise ValueError('error ledger did not reconcile')
    # Glob includes only top-level timeline process receipts, excluding oracle.
    process=[json.loads(p.read_text()) for p in OUT.glob('timelines/*/*/seed_*/*_process/process.json')]
    from experiments.run_failure_guided_synthesis import source_hash
    lock=json.loads((OUT/'holdout_open.lock.json').read_text())
    if lock['source_sha256']!=source_hash():raise ValueError('frozen source changed')
    if lock['models_sha256']!=file_hash(OUT/'models.lock.json'):raise ValueError('frozen model manifest changed')
    for m in models:
        if file_hash(m['policy'])!=m['policy_sha256'] or file_hash(m['train_log'])!=m['train_log_sha256']:raise ValueError('frozen model inputs changed')
    for cfg in json.loads((OUT/'jobs.lock.json').read_text()):
        spec=json.loads(Path(cfg).read_text())
        for name in ['graph','train','pool']:
            if file_hash(spec[name])!=spec[name+'_sha256']:raise ValueError('public input changed')
    oracle_audits=[json.loads(p.read_text()) for p in OUT.glob('timelines/**/oracle/access_audit.json')]
    if len(oracle_audits)!=160 or any(a['blocked_reads'] for a in oracle_audits):raise ValueError('oracle read audit failed')
    write('final_integrity_audit.json',dict(matched_groups=len(matched),same_observations_all=True,query_initials_matched=True,
        bias_diagnostic_models=len(diagnostics),exact_depth3_models=sum('exact_depth3_unavoidable_fn' in d for d in diagnostics),
        ledger_reconciled=True,oracle_audits=len(oracle_audits),oracle_forbidden_reads=0,frozen_source_matched=True,frozen_models_and_inputs_matched=True,processes=len(process),all_processes_completed=all(p['status']=='completed' for p in process),
        wall_seconds=stats([p['wall_seconds'] for p in process]),peak_rss_bytes=stats([p['peak_rss_bytes'] for p in process]),
        source_lock_sha256=json.loads((OUT/'holdout_open.lock.json').read_text())['source_sha256'],
        key_artifacts={name:file_hash(OUT/name) for name in ['protocol.lock.json','models.lock.json','results.json','results.csv','native_checks.json','query_audit.json','bias_capacity_diagnostics.json']}))

if __name__=='__main__':main()
