"""Four-phase, frozen historical scope-search shadow experiment."""
import argparse
from collections import Counter
from pathlib import Path
import importlib.util
import json
import resource
import subprocess
import sys
from time import perf_counter
import traceback

sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT),str(ROOT.parent/'log-capability-diagnosis')]
import diagnose as base
from solver import maximum_coverage,union
from scope_search import generate,PARAMETERS
from src.incremental.policy import PolicyRule,SemanticCache

PRIOR=base.PRIOR
DIAG=base.DEFAULT_OUTPUT
DIRECT=base.WORKSPACE/'reviews/log-pool-pattern-shadow-20261029'
DIRECT_SOURCE=ROOT.parent/'log-pool-pattern-shadow'
OUTPUT=base.WORKSPACE/'reviews/log-scope-search-shadow-20261030'
NEW_PROFILES=['Q-select','Q-search']
COMPARISONS=['M0','D0','M0+D0','Q-select','M0+Q-select','Q-search','M0+Q-search']
read,write,sha,digest=base.read,base.write,base.sha,base.digest


def own_files():
    return {p.name:sha(p) for p in sorted(ROOT.iterdir()) if p.suffix in {'.py','.md'}}


def key(g):
    return f"{g['dataset']}_{g['seed']}_{g['strategy']}"


def permission(r):
    q=r['request'];return q['subject_id'],q['object_id'],q['action']


def public_input(inputs):
    records={};frames=[]
    for b,s in enumerate(inputs['frames']):
        for r in s['batch_records']:records[r['request']['request_id']]=permission(r)
        frames.append(dict(batch=b,current_policy=s['current_policy'],
            promoted_permissions=sorted({records[i] for i in s['profiles']['M0']['promoted_record_ids']}),
            outstanding_permissions=sorted({permission(r) for r in s['profiles']['M0']['outstanding_records']})))
    return dict(users=inputs['users'],objects=inputs['objects'],frames=frames)


def project(value,template):
    if isinstance(template,dict):return {k:project(value[k],v) for k,v in template.items()}
    if isinstance(template,(list,tuple)):
        assert len(value)==len(template)
        return [project(a,b) for a,b in zip(value,template)]
    return value


def check_hashes(files):
    for path,h in files.items():assert sha(path)==h, f'Protected input changed: {path}'


def preflight(out):
    out.mkdir(parents=True,exist_ok=True)
    if (out/'preflight_audit.json').exists():
        audit=read(out/'preflight_audit.json');assert audit['source_files']==own_files()
        check_hashes(read(out/'input_hashes.json')['files']);print('PREFLIGHT already passed',flush=True);return
    source=own_files();tests=subprocess.run([sys.executable,'-B','-m','unittest','discover','-s',str(ROOT),'-v'],
        text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    (out/'unit_tests.log').write_text(tests.stdout);assert tests.returncode==0,tests.stdout
    assert read(DIRECT/'independent_audit.json')['status']=='passed'
    assert read(DIRECT/'final_delivery_audit.json')['status']=='passed'
    files=dict(read(DIRECT/'input_hashes.json')['files'])
    for name,h in read(DIRECT/'artifact_inventory.json')['files'].items():files[str(DIRECT/name)]=h
    files[str(DIRECT/'artifact_inventory.json')]=sha(DIRECT/'artifact_inventory.json')
    for name,h in read(DIRECT/'protocol.json')['source_files'].items():files[str(DIRECT_SOURCE/name)]=h
    check_hashes(files);base.forbid_execution();groups=[];started=perf_counter();cases=0
    configurations=read(PRIOR/'snapshot_protocol.json')['configurations']
    for g in base.groups():
        begun=perf_counter();inputs=read(PRIOR/g['folder']/'snapshot_input.json.gz')
        pub=public_input(inputs);path=out/'public_inputs'/f'{key(g)}.json.gz';write(path,pub)
        files[str(path)]=sha(path);users,objects=base.catalogue(pub)
        old=read(DIRECT/'public_pools'/f'{key(g)}.json.gz');checked=[]
        for f,old_frame in zip(pub['frames'],old['frames']):
            result=generate(users,objects,[base.parse_rule(r) for r in f['current_policy']],
                f['promoted_permissions'],f['outstanding_permissions'],'D0',
                configurations[g['dataset']]['M0']['max_expansion_risk'],PolicyRule)
            expected=old_frame['result']
            for field in ['candidates','proposal_trace','counters']:
                assert project(result[field],expected[field])==project(expected[field],expected[field]),(key(g),f['batch'],field)
            # A semantic witness is included for every proposal, including duplicates.
            checks=[dict(candidate_id=t['candidate_id'],new_allow_count=t['new_allow_count']) for t in result['proposal_trace']]
            assert len(checks)==len(expected['proposal_trace'])
            checked.append(dict(batch=f['batch'],candidate_digest=digest(result['candidates']),
                proposal_digest=digest(project(result['proposal_trace'],expected['proposal_trace'])),
                counters=result['counters'],proposal_semantics_checked=len(checks),
                atoms_digest=digest({a:t['atoms'] for a,t in result['search_trace'].items()}),
                search_path_digest=digest({a:[r[:4]+[r[7]] for r in t['rows']] for a,t in result['search_trace'].items()})))
            cases+=1
        assert len(checked)==8
        groups.append(dict(dataset=g['dataset'],seed=g['seed'],strategy=g['strategy'],frames=checked,
                           elapsed_seconds=perf_counter()-begun))
        write(out/'preflight_progress.json',dict(completed=len(groups),expected=54,snapshots=cases))
        print('PREFLIGHT',len(groups),'/54',key(g),f'{perf_counter()-begun:.2f}s',flush=True)
    assert cases==432 and source==own_files() and base.CALLS==dict(generator=0,reviewer=0,pipeline=0)
    check_hashes(files);write(out/'input_hashes.json',dict(files=files))
    write(out/'d0_replay.json',dict(status='passed',snapshots=cases,groups=groups))
    write(out/'preflight_audit.json',dict(status='passed',source_files=source,
        protected_files=len(files),d0_snapshots=cases,unit_tests_passed=True,
        candidate_proposal_order_counters_and_semantics_match=True,
        elapsed_seconds=perf_counter()-started,no_reviewer_calls=True))


def freeze(out):
    if (out/'protocol.json').exists():unchanged(out);print('FREEZE already locked',flush=True);return
    audit=read(out/'preflight_audit.json');assert audit['status']=='passed' and audit['source_files']==own_files()
    check_hashes(read(out/'input_hashes.json')['files'])
    source=own_files()
    write(out/'protocol.json',dict(recorded_at_utc=base.now(),source_files=source,source_sha256=digest(source),
        input_hashes_sha256=sha(out/'input_hashes.json'),preflight_sha256=sha(out/'preflight_audit.json'),
        replay_sha256=sha(out/'d0_replay.json'),parameters=PARAMETERS,
        main_profile='Q-search',diagnostic_profile='Q-select',formula='d^2 / (|NewAllow| * (1 + native WSC))',
        tie_break='Q descending (exact rational), demand count descending, promoted unique support descending, native canonical key',
        atom_selection='Exactly frozen D0 top-96 by outstanding then promoted support, lexical traversal',
        Q_select='D0 explored states/beam; Q final proposal ordering',Q_search='Q beam and Q final proposal ordering',
        snapshots=432,new_generator_calls=864,d0_preflight_calls=432,comparisons=COMPARISONS,
        search_round_robin='action at each length; proposals by (length, action)',
        no_AHP_changes=True,no_reviewer_calls=True,no_new_logs=True,no_new_seeds=True,no_pipeline_runs=True,
        labels='Posthoc evaluation only; generation reads sanitized public input files only',
        optimizer=dict(K=10,limits_seconds=[30,180],retains_timeouts_with_bounds=True),
        decision_gate=dict(exclusive_correct_edocument_seeds=2,mean_T_gain_vs_M0=.01,
            positive_T_seed_count_vs_M0=4,positive_mean_T_gain_vs_M0_D0=True,positive_T_seed_count_vs_M0_D0=4,
            correctness_required=True,conservative_bounds_can_prove_gate=True),
        aggregation='Nonempty-residual batches in stream -> strategies within seed -> mean six seeds; pooled separate',
        bootstrap=dict(paired_seed_resamples=10000,RNG=42,exploratory=True),
        stop='Report only; no independent validation, feedback or workflow/default adoption'))
    print('FREEZE',digest(source),flush=True)


def unchanged(out):
    p=read(out/'protocol.json');assert p['source_files']==own_files(),'Source changed after freeze'
    assert sha(out/'input_hashes.json')==p['input_hashes_sha256']
    assert sha(out/'preflight_audit.json')==p['preflight_sha256'] and sha(out/'d0_replay.json')==p['replay_sha256']
    check_hashes(read(out/'input_hashes.json')['files']);return p


def generate_group(out,g):
    pub=read(out/'public_inputs'/f'{key(g)}.json.gz');users,objects=base.catalogue(pub)
    risk=read(PRIOR/'snapshot_protocol.json')['configurations'][g['dataset']]['M0']['max_expansion_risk']
    frames=[];started=perf_counter()
    for f in pub['frames']:
        profiles={}
        for profile in NEW_PROFILES:
            profiles[profile]=generate(users,objects,[base.parse_rule(r) for r in f['current_policy']],
                f['promoted_permissions'],f['outstanding_permissions'],profile,risk,PolicyRule)
        frames.append(dict(batch=f['batch'],profiles=profiles))
    path=out/'public_pools'/f'{key(g)}.json.gz'
    write(path,dict(dataset=g['dataset'],seed=g['seed'],strategy=g['strategy'],frames=frames,
                   source_sha256=read(out/'protocol.json')['source_sha256'],
                   public_input_sha256=sha(out/'public_inputs'/f'{key(g)}.json.gz')))
    return dict(dataset=g['dataset'],seed=g['seed'],strategy=g['strategy'],path=str(path.relative_to(out)),
                sha256=sha(path),elapsed_seconds=perf_counter()-started)


def evaluate_group(out,g,public_index):
    started=perf_counter();folder=PRIOR/g['folder'];pub=read(out/'public_inputs'/f'{key(g)}.json.gz')
    generated=read(out/public_index['path']);old=read(DIAG/'groups'/f'{key(g)}.json.gz')
    direct=read(DIRECT/'evaluated'/f'{key(g)}.json.gz');native=read(folder/'snapshot_pools.json.gz')
    ref=read(folder/'evaluation_reference.json.gz');users,objects=base.catalogue(pub);cache=SemanticCache(maxsize=16)
    risk=read(PRIOR/'snapshot_protocol.json')['configurations'][g['dataset']]['M0']['max_expansion_risk']
    frames=[];rows=[]
    for b,(f,public) in enumerate(zip(pub['frames'],generated['frames'])):
        before=cache.policy([base.parse_rule(r) for r in f['current_policy']],users,objects)
        truth=cache.policy([base.parse_rule(r) for r in ref['ground_truth'][b]],users,objects)
        R=set(map(tuple,old['snapshots'][b]['R']));requested=set(map(tuple,f['outstanding_permissions']))
        m0=old['snapshots'][b]['profiles']['M0'];native_map={c['candidate_id']:c for c in native[b]['profiles']['M0']['candidates']}
        m0_pool=[]
        for c in m0['distinct_valid_candidates']:
            ident=c['representative_id'];new=frozenset(cache.rule(base.parse_rule(native_map[ident]['rule']),users,objects)-before)
            assert new and new<=truth
            m0_pool.append((ident,new))
        U0=union([new&R for _,new in m0_pool]);d0=direct['frames'][b]['comparisons']
        comparisons={};proposal_evaluation={};retained_evaluation={}
        # Three controls are read from their frozen artifacts, never regenerated here.
        for profile,source in [('M0',None),('D0','D'),('M0+D0','M0+D')]:
            if source:
                previous=d0[source];row=dict(previous['row'],profile=profile)
                comparisons[profile]=dict(previous,row=row,reused_from_frozen_direct=True)
            else:
                answer=m0['solver'];row=dict(dataset=g['dataset'],seed=g['seed'],strategy=g['strategy'],batch=b,profile=profile,R=len(R),
                    U_count=len(U0),T_lower=answer['lower'],T_upper=answer['upper'],exact=answer['exact'],
                    U=len(U0)/len(R) if R else None,T_lower_coverage=answer['lower']/len(R) if R else None,
                    T_upper_coverage=answer['upper']/len(R) if R else None,U_gain=0. if R else None,
                    T_gain_lower=0. if R else None,T_gain_upper=0. if R else None,exclusive_count=0,lost_count=0,
                    valid_distinct_candidates=len(m0_pool),solver_seconds=0.)
                comparisons[profile]=dict(row=row,solver=answer,valid_candidate_ids=[i for i,_ in m0_pool],
                    valid_candidate_residual_rights=[sorted(new&R) for _,new in m0_pool],
                    witness_rights=sorted(union([m0_pool[i][1]&R for i in answer['selected_indices']])),
                    exclusive_rights=[],lost_rights=[],reused_from_frozen_diagnosis=True)
            rows.append(comparisons[profile]['row'])
        for profile in NEW_PROFILES:
            result=public['profiles'][profile];valid=[];seen=set();evaluation=[];proposal_rows=[]
            for trial in result['proposal_trace']:
                new=frozenset(cache.rule(base.parse_rule(trial['rule']),users,objects)-before)
                gate,correct,r=base.candidate_status(new,truth,requested,risk)
                assert len(new)==trial['new_allow_count'] and len(new&requested)==trial['demand_count']
                proposal_rows.append(dict(ordinal=trial['ordinal'],candidate_id=trial['candidate_id'],status=trial['status'],
                    correct=correct,gate=gate,new_allow_count=len(new),invalid_count=len(new-truth),
                    residual_count=len(new&R),new_allow_sha256=digest(sorted(new)),Q=trial['Q'],
                    demand_count=len(new&requested),expansion_ratio=len(new)/len(new&requested) if new&requested else None))
                if trial['status']=='retained':
                    assert gate
                    evaluation.append(dict(candidate_id=trial['candidate_id'],correct=correct,
                        invalid_count=len(new-truth),new_allow_sha256=digest(sorted(new)),residual_rights=sorted(new&R)))
                    if correct and new not in seen:valid.append((trial['candidate_id'],new));seen.add(new)
            proposal_evaluation[profile]=proposal_rows;retained_evaluation[profile]=evaluation
            combined=list(m0_pool);known={new for _,new in m0_pool}
            for ident,new in valid:
                if new not in known:combined.append((ident,new));known.add(new)
            for name,pool in [(profile,valid),('M0+'+profile,combined)]:
                covers=[new&R for _,new in pool];U=union(covers)
                incumbent=m0['solver']['selected_indices'] if name.startswith('M0+') else ()
                answer=maximum_coverage(covers,10,incumbent=incumbent)
                row=dict(dataset=g['dataset'],seed=g['seed'],strategy=g['strategy'],batch=b,profile=name,R=len(R),
                    U_count=len(U),T_lower=answer['lower'],T_upper=answer['upper'],exact=answer['exact'],
                    U=len(U)/len(R) if R else None,T_lower_coverage=answer['lower']/len(R) if R else None,
                    T_upper_coverage=answer['upper']/len(R) if R else None,U_gain=(len(U)-len(U0))/len(R) if R else None,
                    T_gain_lower=(answer['lower']-m0['solver']['upper'])/len(R) if R else None,
                    T_gain_upper=(answer['upper']-m0['solver']['lower'])/len(R) if R else None,
                    exclusive_count=len(U-U0),lost_count=len(U0-U),valid_distinct_candidates=len(pool),
                    solver_seconds=answer['solver_seconds'])
                if name.startswith('M0+'):
                    assert U0<=U and answer['lower']>=m0['solver']['lower']
                comparisons[name]=dict(row=row,solver=answer,valid_candidate_ids=[i for i,_ in pool],
                    valid_candidate_residual_rights=[sorted(c) for c in covers],
                    selected_ids=[pool[i][0] for i in answer['selected_indices']],
                    witness_rights=sorted(union([covers[i] for i in answer['selected_indices']])),
                    exclusive_rights=sorted(U-U0),lost_rights=sorted(U0-U))
                rows.append(row)
        # Paired differences use lower(new)-upper(control), including unresolved cells.
        for name,saved in comparisons.items():
            r=saved['row'];d=d0['M0+D']['row'];own_d=d0['D']['row']
            r['T_vs_M0_D0_lower']=(r['T_lower']-d['T_upper'])/len(R) if R else None
            r['T_vs_M0_D0_upper']=(r['T_upper']-d['T_lower'])/len(R) if R else None
            r['U_vs_D0']=(r['U_count']-own_d['U_count'])/len(R) if R else None
        frames.append(dict(batch=b,R=sorted(R),M0_U=sorted(U0),comparisons=comparisons,
            proposal_evaluation=proposal_evaluation,retained_evaluation=retained_evaluation))
    path=out/'evaluated'/f'{key(g)}.json.gz';write(path,dict(dataset=g['dataset'],seed=g['seed'],strategy=g['strategy'],
        frames=frames,rows=rows,evaluation_cache=cache.info(),elapsed_seconds=perf_counter()-started,
        public_pool_sha256=public_index['sha256']))
    return dict(dataset=g['dataset'],seed=g['seed'],strategy=g['strategy'],path=str(path.relative_to(out)),
                sha256=sha(path),rows=rows,elapsed_seconds=perf_counter()-started)


def shadow(out):
    protocol=unchanged(out);base.forbid_execution();started=perf_counter();generation=[];evaluation=[]
    for g in base.groups():
        try:
            item=generate_group(out,g);generation.append(item)
        except Exception:
            write(out/'failure.json',dict(phase='generation',group=key(g),error=traceback.format_exc()));raise
        write(out/'progress.json',dict(phase='generation',completed=len(generation),expected=54))
        print('GENERATE',len(generation),'/54',key(g),f"{item['elapsed_seconds']:.2f}s",flush=True)
    write(out/'generation_index.json',dict(groups=generation,source_sha256=protocol['source_sha256'],all_public_pools_exported_before_evaluation=True))
    for g,item in zip(base.groups(),generation):
        try:
            result=evaluate_group(out,g,item);evaluation.append(result)
        except Exception:
            write(out/'failure.json',dict(phase='evaluation',group=key(g),error=traceback.format_exc()));raise
        write(out/'progress.json',dict(phase='evaluation',completed=len(evaluation),expected=54))
        print('EVALUATE',len(evaluation),'/54',key(g),f"{result['elapsed_seconds']:.2f}s",flush=True)
    assert base.CALLS==dict(generator=0,reviewer=0,pipeline=0)
    write(out/'index.json',dict(status='completed',groups=evaluation,source_sha256=protocol['source_sha256']))
    base.csv_write(out/'snapshot_comparison.csv',[r for g in evaluation for r in g['rows']])
    write(out/'costs.json',dict(scope='Serial instrumented historical shadow; not pipeline runtime or a speedup benchmark',
        total_shadow_seconds=perf_counter()-started,generation_stage_seconds=sum(g['elapsed_seconds'] for g in generation),
        evaluation_stage_seconds=sum(g['elapsed_seconds'] for g in evaluation),
        generator_calls=864,d0_preflight_generator_calls=432,reviewer_calls=0,new_logs=0,new_seeds=0,
        legacy_pipeline_generator_calls=base.CALLS['generator'],pipeline_calls=base.CALLS['pipeline'],
        peak_shadow_process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    unchanged(out)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase',choices=['preflight','freeze','shadow','report'],required=True)
    p.add_argument('--output',type=Path,default=OUTPUT)
    args=p.parse_args();out=args.output.resolve()
    if args.phase=='report':
        from report_scope import report
        report(out)
    else:{'preflight':preflight,'freeze':freeze,'shadow':shadow}[args.phase](out)


if __name__=='__main__':main()
