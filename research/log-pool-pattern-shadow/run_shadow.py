"""Decompose missing correct pools, then test direct patterns without feedback."""
import argparse
from collections import defaultdict
from datetime import datetime,timezone
import csv
import json
from pathlib import Path
import resource
import statistics
import subprocess
import sys
from time import perf_counter
import traceback

sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent/'log-capability-diagnosis'
sys.path[:0]=[str(ROOT),str(BASE)]
import diagnose as base
from solver import maximum_coverage,union
from patterns import generate,PARAMETERS,permission
from src.incremental.policy import SemanticCache,PolicyRule

PRIOR=base.PRIOR
DIAG=base.DEFAULT_OUTPUT
OUTPUT=base.WORKSPACE/'reviews/log-pool-pattern-shadow-20261029'
CATEGORIES=['correct_but_gate_filtered','covered_only_by_invalid_rules','unobserved_no_raw_scope',
 'observed_not_denied_no_raw_scope','denied_not_promoted_no_raw_scope','promoted_no_graph_no_raw_scope',
 'graph_no_source_no_raw_scope','sources_fail_grammar_no_raw_scope','grammar_source_no_raw_scope']
read,write,sha,digest=base.read,base.write,base.sha,base.digest


def own_files():
    return {str(p.relative_to(ROOT)):sha(p) for p in sorted(ROOT.iterdir()) if p.suffix in {'.py','.md'}}


def unchanged(out):
    p=read(out/'protocol.json')
    assert own_files()==p['source_files'],'Shadow source changed after freeze'
    assert sha(out/'input_hashes.json')==p['input_hashes_sha256']
    for path,h in read(out/'input_hashes.json')['files'].items():assert sha(path)==h,path
    return p


def preflight(out):
    if (out/'protocol.json').exists():unchanged(out);return
    out.mkdir(parents=True,exist_ok=True)
    tests=subprocess.run([sys.executable,'-B','-m','unittest','discover','-s',str(ROOT),'-v'],
        text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    (out/'unit_tests.log').write_text(tests.stdout)
    assert tests.returncode==0,'Pattern tests failed'
    base.assert_unchanged(DIAG)
    assert read(DIAG/'independent_audit.json')['status']=='passed'
    assert read(DIAG/'final_delivery_audit.json')['status']=='passed'
    files=dict(read(DIAG/'input_hashes.json')['files'])
    for name,h in read(DIAG/'artifact_inventory.json')['files'].items():
        path=DIAG/name;assert sha(path)==h;files[str(path)]=h
    files[str(DIAG/'artifact_inventory.json')]=sha(DIAG/'artifact_inventory.json')
    for name,h in read(DIAG/'protocol.json')['diagnostic_source_files'].items():
        path=BASE/name;assert sha(path)==h;files[str(path)]=h
    write(out/'input_hashes.json',dict(files=files))
    source=own_files()
    write(out/'protocol.json',dict(recorded_at_utc=base.now(),source_files=source,source_sha256=digest(source),
        input_hashes_sha256=sha(out/'input_hashes.json'),snapshots=432,new_generator_calls=432,
        generator_parameters=PARAMETERS,profile_scope='M0 evidence and pre-review policy only',
        comparisons=['M0','D','M0+D'],D='Direct bounded attribute-pattern search, not a published-method reproduction',
        no_reviewer_calls=True,no_new_logs=True,no_new_seeds=True,no_pipeline_runs=True,serial=True,
        no_AHP_or_normalization_changes=True,oracle_labels='Evaluation only, after label-free generation exports',
        ranking_search='Round robin action x literal count; within bucket prioritize unique outstanding evidence then unique promoted evidence; no validity labels',
        eligibility='Same observable risk gate as native domain; both attribute sides; no new relations',
        generation_inputs='Public catalogue, Pt and promoted/outstanding records only; evaluator cache never shared',
        optimizer=dict(K=10,limits_seconds=[30,180],same_as_previous_diagnosis=True),
        useful_pool_gate=dict(exclusive_correct_edocument_seeds=2,positive_mean_union_U_gain=True),
        next_pipeline_proposal_gate=dict(edocument_mean_union_T_gain=.01,positive_seeds=4),
        aggregation='Nonempty residual batch mean per stream, strategy mean per seed, mean six seeds; pooled separate',
        interpretation='Shadow candidate capability only, never achieved recovery or deployment safety',
        stop='Report; no feedback or workflow/default adoption'))
    write(out/'preflight_audit.json',dict(status='passed',protected_files=len(files),
        previous_diagnosis_sha256=sha(DIAG/'independent_audit.json'),previous_inputs_unchanged=True))
    print('PREFLIGHT frozen',digest(source),'protected files',len(files),flush=True)


def graph_rights(structure):
    return {(e['subject'].removeprefix('u::'),e['object'].removeprefix('r::'),action)
        for action,g in structure['graph'].items() for e in g['edges']}


def classify_missing(missing,all_raw,valid_raw,observed,denied,promoted,graph,sources,grammar):
    buckets={k:set() for k in CATEGORIES}
    for p in missing:
        if p in valid_raw:k='correct_but_gate_filtered'
        elif p in all_raw:k='covered_only_by_invalid_rules'
        elif p not in observed:k='unobserved_no_raw_scope'
        elif p not in denied:k='observed_not_denied_no_raw_scope'
        elif p not in promoted:k='denied_not_promoted_no_raw_scope'
        elif p not in graph:k='promoted_no_graph_no_raw_scope'
        elif p not in sources:k='graph_no_source_no_raw_scope'
        elif p not in grammar:k='sources_fail_grammar_no_raw_scope'
        else:k='grammar_source_no_raw_scope'
        buckets[k].add(p)
    assert union(list(buckets.values()))==missing and sum(map(len,buckets.values()))==len(missing)
    return buckets


def run_group(out,g):
    start=perf_counter();folder=PRIOR/g['folder'];inputs=read(folder/'snapshot_input.json.gz')
    native=read(folder/'snapshot_pools.json.gz');trace=read(folder/'replay_operational_trace.json.gz')
    key=f"{g['dataset']}_{g['seed']}_{g['strategy']}"
    cfg=read(PRIOR/'snapshot_protocol.json')['configurations'][g['dataset']]['M0']
    # Only public data is restored here. No reference or target data is loaded.
    users,objects=base.catalogue(dict(users=inputs['users'],objects=inputs['objects']))
    public_cache=SemanticCache();records={};public=[]
    for b,snap in enumerate(inputs['frames']):
        for r in snap['batch_records']:records[r['request']['request_id']]=r
        promoted=[records[i] for i in snap['profiles']['M0']['promoted_record_ids']]
        public.append(dict(batch=b,result=generate(users,objects,[base.parse_rule(r) for r in snap['current_policy']],
            promoted,snap['profiles']['M0']['outstanding_records'],public_cache,PolicyRule,cfg['max_expansion_risk'])))
    public_path=out/'public_pools'/f'{key}.json.gz'
    write(public_path,dict(scope='Label-free generation before reference is loaded',dataset=g['dataset'],seed=g['seed'],
        strategy=g['strategy'],frames=public))
    # The generation cache is not used for truth/target evaluation.
    old=read(DIAG/'groups'/f'{key}.json.gz')
    ref=read(folder/'evaluation_reference.json.gz');cache=SemanticCache()
    sem=lambda rs:cache.policy([base.parse_rule(r) for r in rs],users,objects)
    observed=set();denied=set();all_records={};details=[];rows=[];funnel_rows=[]
    for b,snap in enumerate(inputs['frames']):
        before=sem(snap['current_policy']);truth=sem(ref['ground_truth'][b]);previous=old['snapshots'][b]
        residual=set(map(tuple,previous['R']));m0=previous['profiles']['M0'];U0=union([set(map(tuple,c['residual_rights'])) for c in m0['distinct_valid_candidates']])
        missing=residual-U0
        for r in snap['batch_records']:
            observed.add(permission(r));all_records[r['request']['request_id']]=r
            if r['decision']=='Deny':denied.add(permission(r))
        promoted={permission(all_records[i]) for i in snap['profiles']['M0']['promoted_record_ids']}
        graph=graph_rights(snap['profiles']['M0']['structure']);sources=set();grammar=set()
        for source in native[b]['profiles']['M0']['generation'].get('source_trace',[]):
            right={(u.removeprefix('u::'),o.removeprefix('r::'),source['action']) for u in source['subjects'] for o in source['objects']}
            sources|=right
            if source['grammar_eligible']:grammar|=right
        assert sources<=graph
        all_raw=set();valid_raw=set();native_new=[]
        for c in native[b]['profiles']['M0']['candidates']:
            new=frozenset(cache.rule(base.parse_rule(c['rule']),users,objects)-before)
            all_raw|=new&residual
            if new and new<=truth:valid_raw|=new&residual
        for c in m0['distinct_valid_candidates']:
            raw=next(r for r in native[b]['profiles']['M0']['candidates'] if r['candidate_id']==c['representative_id'])
            native_new.append((c['representative_id'],frozenset(cache.rule(base.parse_rule(raw['rule']),users,objects)-before)))
        buckets=classify_missing(missing,all_raw,valid_raw,observed,denied,promoted,graph,sources,grammar)
        n=len(residual);frow=dict(dataset=g['dataset'],seed=g['seed'],strategy=g['strategy'],batch=b,R=n,missing=len(missing))
        for k,v in buckets.items():frow[k+'_count']=len(v);frow[k]=len(v)/n if n else None
        for name,available in [('observed',observed),('promoted',promoted),('graph',graph),('grammar_source',grammar),('any_raw_scope',all_raw)]:
            frow['missing_with_'+name+'_count']=len(missing&available)
            frow['missing_with_'+name]=len(missing&available)/n if n else None
        frow['generalization_cap_reached']=bool(native[b]['profiles']['M0']['generation'].get('batch_budget_exhausted',0))
        funnel_rows.append(frow)
        requested={permission(r) for r in snap['profiles']['M0']['outstanding_records']}
        direct=[];evaluation=[];seen=set()
        for c in public[b]['result']['candidates']:
            new=frozenset(cache.rule(base.parse_rule(c['rule']),users,objects)-before)
            gate,valid,risk=base.candidate_status(new,truth,requested,cfg['max_expansion_risk'])
            assert gate and len(new)==c['new_allow_count'] and abs(risk-c['expansion_risk'])<1e-12
            evaluation.append(dict(candidate_id=c['candidate_id'],valid=valid,invalid_new_permissions=len(new-truth),
                new_allow_sha256=digest(sorted(new)),residual_rights=sorted(new&residual)))
            if valid and new not in seen:direct.append((c['candidate_id'],new));seen.add(new)
        combined=list(native_new);known={new for _,new in native_new}
        for identity,new in direct:
            if new not in known:combined.append((identity,new));known.add(new)
        comparisons={}
        for profile,pool in [('D',direct),('M0+D',combined)]:
            covers=[set(new)&residual for _,new in pool];u=union(covers);incumbent=[]
            if profile=='M0+D':
                chosen=set(m0['solver']['selected_indices']);incumbent=sorted(chosen)
            answer=maximum_coverage(covers,10,incumbent=incumbent)
            if profile=='M0+D':assert answer['lower']>=m0['row']['T_lower'] and U0<=u
            row=dict(dataset=g['dataset'],seed=g['seed'],strategy=g['strategy'],batch=b,profile=profile,R=n,
                U_count=len(u),T_lower=answer['lower'],T_upper=answer['upper'],exact=answer['exact'],
                U=len(u)/n if n else None,T_lower_coverage=answer['lower']/n if n else None,
                T_upper_coverage=answer['upper']/n if n else None,exclusive_count=len(u-U0),lost_count=len(U0-u),
                U_gain=(len(u)-len(U0))/n if n else None,
                T_gain_lower=(answer['lower']-m0['row']['T_upper'])/n if n else None,
                T_gain_upper=(answer['upper']-m0['row']['T_lower'])/n if n else None,
                valid_distinct_candidates=len(pool),solver_seconds=answer['solver_seconds'])
            rows.append(row);comparisons[profile]=dict(row=row,solver=answer,
                valid_candidate_ids=[identity for identity,_ in pool],
                valid_candidate_residual_rights=[sorted(c) for c in covers],
                selected_ids=[pool[i][0] for i in answer['selected_indices']],
                witness_rights=sorted(union([covers[i] for i in answer['selected_indices']])),
                exclusive_rights=sorted(u-U0),lost_rights=sorted(U0-u))
        rows.append(dict(dataset=g['dataset'],seed=g['seed'],strategy=g['strategy'],batch=b,profile='M0',R=n,
            U_count=len(U0),T_lower=m0['row']['T_lower'],T_upper=m0['row']['T_upper'],exact=m0['row']['optimal_proven'],
            U=len(U0)/n if n else None,T_lower_coverage=m0['row']['T_lower']/n if n else None,
            T_upper_coverage=m0['row']['T_upper']/n if n else None,exclusive_count=0,lost_count=0,U_gain=0. if n else None,
            T_gain_lower=0. if n else None,T_gain_upper=0. if n else None,valid_distinct_candidates=len(native_new),solver_seconds=0.))
        details.append(dict(batch=b,R=sorted(residual),M0_U=sorted(U0),missing_buckets={k:sorted(v) for k,v in buckets.items()},
            funnel=frow,direct_evaluation=evaluation,comparisons=comparisons))
    path=out/'evaluated'/f'{key}.json.gz'
    write(path,dict(dataset=g['dataset'],seed=g['seed'],strategy=g['strategy'],frames=details,rows=rows,
        funnel_rows=funnel_rows,evaluation_cache=cache.info(),public_pool_sha256=sha(public_path)))
    return dict(dataset=g['dataset'],seed=g['seed'],strategy=g['strategy'],public_pool=str(public_path.relative_to(out)),
        public_pool_sha256=sha(public_path),evaluated=str(path.relative_to(out)),evaluated_sha256=sha(path),
        rows=rows,funnel_rows=funnel_rows,elapsed_seconds=perf_counter()-start,
        generation_seconds=sum(x['result']['elapsed_seconds'] for x in public),
        counters={k:sum(x['result']['counters'].get(k,0) for x in public) for k in set().union(*(x['result']['counters'] for x in public))})


def run(out):
    protocol=unchanged(out);started=perf_counter();index=[];base.forbid_execution()
    for number,g in enumerate(base.groups(),1):
        try:result=run_group(out,g)
        except Exception:
            write(out/'failure.json',dict(group=g['folder'],completed=index,error=traceback.format_exc(),no_silent_exclusion=True));raise
        index.append(result);write(out/'progress.json',dict(completed=len(index),expected=54,groups=index))
        print(f"SHADOW {number}/54 {g['dataset']}/{g['seed']}/{g['strategy']}: {result['elapsed_seconds']:.2f}s",flush=True)
    write(out/'index.json',dict(status='completed',groups=index,source_sha256=protocol['source_sha256']))
    base.csv_write(out/'snapshot_comparison.csv',[r for g in index for r in g['rows']])
    base.csv_write(out/'missing_pool_funnel.csv',[r for g in index for r in g['funnel_rows']])
    write(out/'costs.json',dict(scope='Serial instrumented shadow analysis, not pipeline runtime or a speedup benchmark',
        elapsed_seconds=perf_counter()-started,new_generator_calls=432,reviewer_calls=0,legacy_generator_calls=base.CALLS['generator'],
        pipeline_calls=base.CALLS['pipeline'],generation_seconds=sum(g['generation_seconds'] for g in index),
        optimizer_seconds=sum(r['solver_seconds'] for g in index for r in g['rows']),
        peak_diagnostic_process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    unchanged(out)


def summarize(rows,metrics,profiles):
    seeds=[]
    for ds in base.DOMAINS:
        for seed in base.SEEDS:
            for p in profiles:
                selected=[r for r in rows if r['dataset']==ds and r['seed']==seed and r.get('profile','M0')==p]
                values={k:base.mean([base.mean([r.get(k) for r in selected if r['strategy']==st]) for st in base.STRATEGIES]) for k in metrics}
                seeds.append(dict(dataset=ds,seed=seed,profile=p,**values))
    summaries=[]
    for ds in base.DOMAINS:
        for p in profiles:
            rs=[r for r in seeds if r['dataset']==ds and r['profile']==p]
            summaries.append(dict(dataset=ds,profile=p,**{k:base.mean([r[k] for r in rs]) for k in metrics}))
    return seeds,summaries


def report(out):
    p=unchanged(out);index=read(out/'index.json');rows=[r for g in index['groups'] for r in g['rows']]
    funnel=[r for g in index['groups'] for r in g['funnel_rows']]
    assert len(rows)==1296 and len(funnel)==432
    metrics=['U','T_lower_coverage','T_upper_coverage','U_gain','T_gain_lower','T_gain_upper']
    seeds,summary=summarize(rows,metrics,['M0','D','M0+D']);base.csv_write(out/'seed_metrics.csv',seeds);base.csv_write(out/'summary.csv',summary)
    fm=CATEGORIES+['missing_with_'+k for k in ['observed','promoted','graph','grammar_source','any_raw_scope']]
    fs,fsummary=summarize(funnel,fm,['M0']);base.csv_write(out/'funnel_seed_metrics.csv',fs);base.csv_write(out/'funnel_summary.csv',fsummary)
    intervals=[]
    for ds in base.DOMAINS:
        for profile in ['D','M0+D']:
            for metric in ['U_gain','T_gain_lower']:
                vals=[r[metric] for r in seeds if r['dataset']==ds and r['profile']==profile]
                intervals.append(dict(dataset=ds,profile=profile,metric=metric,**base.bootstrap(vals)))
    base.csv_write(out/'paired_confidence_intervals.csv',intervals)
    pooled=[]
    for ds in base.DOMAINS:
        for profile in ['M0','D','M0+D']:
            rs=[r for r in rows if r['dataset']==ds and r['profile']==profile]
            pooled.append(dict(dataset=ds,profile=profile,**{k:sum(r[k] for r in rs) for k in ['R','U_count','T_lower','T_upper','exclusive_count','lost_count']},
                nonempty_snapshots=sum(r['R']>0 for r in rs),empty_residual_snapshots=sum(r['R']==0 for r in rs),unresolved=sum(not r['exact'] for r in rs)))
    base.csv_write(out/'pooled_counts.csv',pooled)
    extra_seeds=sorted({r['seed'] for r in rows if r['dataset']=='edocument' and r['profile']=='M0+D' and r['exclusive_count']>0})
    edoc=next(r for r in summary if r['dataset']=='edocument' and r['profile']=='M0+D')
    seedgain=[r['T_gain_lower'] for r in seeds if r['dataset']=='edocument' and r['profile']=='M0+D']
    positives=sum(v is not None and v>1e-12 for v in seedgain)
    capability=len(extra_seeds)>=2 and edoc['U_gain'] is not None and edoc['U_gain']>0
    next_stage=capability and edoc['T_gain_lower']>=.01-1e-12 and positives>=4 and all(r['exact'] for r in rows)
    decision=dict(status='shadow_complete',correct_pool_extended=capability,exclusive_edocument_seeds=extra_seeds,
        mean_edocument_union_U_gain=edoc['U_gain'],mean_edocument_union_T_gain=edoc['T_gain_lower'],
        positive_edocument_T_seeds=positives,eligible_to_propose_pipeline_pilot=next_stage,
        actual_recovery_measured=False,reviewer_calls=0,new_logs=0,new_seeds=0,workflow_adopted=False,default_changed=False)
    write(out/'decision.json',decision)
    pct=lambda v:'NA' if v is None else f'{100*v:.3f}%'
    text=['# Phân rã thiếu pool và thử bộ sinh pattern trực tiếp','','Đây là phép thử shadow trên432 snapshot M0 lịch sử; không có reviewer hoặc trajectory policy mới. D là prototype bounded attribute-pattern mining, không phải tái lập nguyên bản một thuật toán đã công bố.','',
        '## Phần thiếu pool đến từ đâu?','','Các nhóm dưới phân rã đúng R−U_M0 theo thứ tự ưu tiên. Tỷ lệ tính trên toàn residual đầu batch, cùng mean batch→strategy→seed như chẩn đoán trước. Nhóm invalid-only được ưu tiên trước availability nên không đồng nghĩa mọi quyền trong đó đã có evidence trực tiếp.','',
        '| Nhóm | University | Workforce | eDocument |','|---|---:|---:|---:|']
    for k in CATEGORIES:text.append('| '+k+' | '+' | '.join(pct(next(r for r in fsummary if r['dataset']==ds)[k]) for ds in base.DOMAINS)+' |')
    text+=['','Availability được đo riêng, không cộng các dòng vì có giao nhau:','','| Quyền thiếu pool có… | University | Workforce | eDocument |','|---|---:|---:|---:|']
    for k in fm[len(CATEGORIES):]:text.append('| '+k+' | '+' | '.join(pct(next(r for r in fsummary if r['dataset']==ds)[k]) for ds in base.DOMAINS)+' |')
    text+=['','Unobserved không có nghĩa không thể suy rộng; graph/source có cạnh cũng không xác nhận rule đúng. Counters grammar/search cap là thông tin cấp batch, không gán thành nguyên nhân nhân quả của từng quyền.','',
        '## Khả năng pool và K10','','| Domain | Pool | U coverage | T K10 (cận dưới) | ΔU so M0 | ΔT so M0 |','|---|---|---:|---:|---:|---:|']
    for r in summary:text.append(f'| {r["dataset"]} | {r["profile"]} | {pct(r["U"])} | {pct(r["T_lower_coverage"])} | {pct(r["U_gain"])} | {pct(r["T_gain_lower"])} |')
    text+=['',f'Bộ sinh trực tiếp mở rộng correct-pool theo cửa đã khóa: **{capability}**; seed eDocument có quyền mới: **{extra_seeds}**. ΔT union eDocument={pct(edoc["T_gain_lower"])}, dương ở{positives}/6seed. Đủ cửa đề xuất pilot toàn pipeline: **{next_stage}**.','',
        'M0+D giữ toàn bộ M0 nên U/T union không giảm là hệ quả của phép hợp; điều cần kiểm tra là có quyền đúng ngoài M0 và lợi thế K10 dương hay không. D đứng riêng mới phản ánh phần mất khi thay hẳn bộ sinh. Không dùng union để tuyên bố D thay thế được M0.','',
        'T dùng oracle hậu kiểm để chọn candidate đúng, không phải recovery đạt được. Chưa tính AHP/ranking hoặc nguy cơ pool mới làm proposal đúng tụt hạng. Không chạy reviewer để kiểm tra chuyển hóa thành recovery trong vòng này.','',
        '## Protocol, trace và chi phí','','D sinh từ unique permission đã promoted, min2subject, hai phía thuộc tính, tối đa4điều kiện,96atom/action, beam8/mỗi hình dạng hai phía,65536lattice intersections và128proposal/batch. Proposal duplicate/rejected vẫn tính trần. Không uid/rid, không quan hệ mới, không oracle labels, không thêm root/child từ M0. Public exports được ghi trước khi đọc reference; cache generation tách cache evaluation.','',
        '[Protocol](protocol.json), [unit tests](unit_tests.log), [preflight](preflight_audit.json), [input hashes](input_hashes.json), [snapshot comparison](snapshot_comparison.csv), [funnel từng snapshot](missing_pool_funnel.csv), [từng seed](seed_metrics.csv), [CI thăm dò](paired_confidence_intervals.csv), [pooled counts riêng](pooled_counts.csv), [index tất cả artifacts](index.json), [chi phí](costs.json).','',
        'Search có thể bị cắt ở atom/beam/lattice/proposal caps; mọi counter và candidate public được giữ. Không quy kết kết quả thành năng lực tối đa của mọi phương pháp itemset. Prototype này không dùng FP-growth đầy đủ.','',
        'Kết quả chỉ thuộc ba catalogue cố định và sáu seed đã dùng. Không đổi cấu hình sau khi thấy nhãn. Dừng tại báo cáo; không đổi workflow/mặc định, không sinh log mới hoặc gọi reviewer.','']
    (out/'BAO_CAO_SHADOW.md').write_text('\n'.join(text))
    write(out/'completion.json',dict(status='completed',source_sha256=p['source_sha256'],snapshots=432,new_generator_calls=432,
        reviewer_calls=0,report_sha256=sha(out/'BAO_CAO_SHADOW.md'),default_changed=False,workflow_adopted=False))
    print('REPORT',json.dumps(decision),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--phase',choices=['preflight','run','report'],required=True);p.add_argument('--output',type=Path,default=OUTPUT)
    args=p.parse_args();out=args.output.resolve()
    {'preflight':preflight,'run':run,'report':report}[args.phase](out)


if __name__=='__main__':main()
