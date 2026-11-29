"""Prespecified aggregates, decision gate, and evaluator-only case readback."""
from collections import Counter
from pathlib import Path
import json
import run_scope as r
from run_scope import base,read,write,sha,digest,union
from src.incremental.policy import SemanticCache,PolicyRule
from scope_search import rule_from_atoms

METRICS=['U','T_lower_coverage','T_upper_coverage','U_gain','T_gain_lower','T_gain_upper',
         'T_vs_M0_D0_lower','T_vs_M0_D0_upper','U_vs_D0']


def aggregate(rows):
    seeds=[];summary=[]
    for ds in base.DOMAINS:
        for profile in r.COMPARISONS:
            for seed in base.SEEDS:
                chosen=[x for x in rows if x['dataset']==ds and x['seed']==seed and x['profile']==profile]
                assert len(chosen)==24
                seeds.append(dict(dataset=ds,seed=seed,profile=profile,**{
                    m:base.mean([base.mean([x[m] for x in chosen if x['strategy']==s]) for s in base.STRATEGIES])
                    for m in METRICS}))
            selected=[x for x in seeds if x['dataset']==ds and x['profile']==profile]
            summary.append(dict(dataset=ds,profile=profile,**{m:base.mean([x[m] for x in selected]) for m in METRICS}))
    return seeds,summary


def known_case(out):
    key='edocument_31001_diverse';public=read(out/'public_pools'/f'{key}.json.gz')['frames'][6]
    inputs=read(out/'public_inputs'/f'{key}.json.gz');frame=inputs['frames'][6]
    users,objects=base.catalogue(inputs);cache=SemanticCache(maxsize=16)
    before=cache.policy([base.parse_rule(x) for x in frame['current_policy']],users,objects)
    old=read(r.DIRECT/'public_pools'/f'{key}.json.gz')['frames'][6]['result']
    evaluated=read(out/'evaluated'/f'{key}.json.gz')['frames'][6]
    known=read(r.DIRECT/'posthoc_target_support_case.json');rows=[]
    for entry in known['rows']:
        rule=base.parse_rule(entry['rule']);action=entry['action']
        atoms=tuple(sorted([('subject',k,next(iter(v))) for k,v in rule.subject_conditions]+
                           [('object',k,next(iter(v))) for k,v in rule.object_conditions]))
        expected=rule_from_atoms(atoms,action,PolicyRule)
        target_remaining=cache.rule(expected,users,objects)-before
        row=dict(action=action,rule=entry['rule'],promoted_support=entry['promoted_support'],
                 remaining_count=len(target_remaining),D0_exact_expression_proposed=any(t['candidate_id']==expected.rule_id for t in old['proposal_trace']),profiles={})
        for profile in r.NEW_PROFILES:
            result=public['profiles'][profile];trace=result['search_trace'].get(action,dict(atoms=[],rows=[]))
            lookup={tuple(x[0]):x for x in trace['rows']};available=list(map(tuple,trace['atoms']))
            explanation='unknown';path=[]
            if not all(atom in available for atom in atoms):explanation='atom_cap_or_atom_support'
            else:
                ids=tuple(sorted(available.index(a) for a in atoms))
                for length in range(1,len(ids)+1):
                    prefix=ids[:length];node=lookup.get(prefix)
                    if node is None:
                        parent=lookup.get(prefix[:-1])
                        explanation='parent_beam_cut' if parent and parent[7] is not None and parent[7]>8 else 'not_visited_or_intersection_cap'
                        break
                    path.append(dict(atom_indices=list(prefix),support=node[2],demand=node[3],new_allow=node[4],
                        Q=node[5]/node[6] if node[6] else None,status=node[1],beam_rank=node[7],
                        proposal_bucket_rank=node[8],proposal_ordinal=node[9]))
                    if node[1]!='eligible':explanation=node[1];break
                    if length==len(ids):
                        if node[9] is None:explanation='final_proposal_cap'
                        else:explanation=next(t['status'] for t in result['proposal_trace'] if t['ordinal']==node[9])
            correct=union([set(map(tuple,c['residual_rights'])) for c in evaluated['retained_evaluation'][profile] if c['correct']])
            row['profiles'][profile]=dict(exact_expression_status=explanation,path=path,
                known_remaining_covered_by_correct_pool=len(target_remaining&correct),
                exact_expression_proposed=any(t['candidate_id']==expected.rule_id for t in result['proposal_trace']))
        rows.append(row)
    answer=dict(dataset='edocument',seed=31001,strategy='diverse',batch=6,rows=rows,
        scope='Evaluator-only readback of previously known case; no reference predicates fed to generation or parameter changes')
    write(out/'known_case_readback.json',answer);return answer


def report(out):
    protocol=r.unchanged(out);audit=read(out/'independent_audit.json');assert audit['status']=='passed'
    index=read(out/'index.json');rows=[x for g in index['groups'] for x in g['rows']]
    assert len(rows)==3024 and len(index['groups'])==54
    seeds,summary=aggregate(rows);base.csv_write(out/'seed_metrics.csv',seeds);base.csv_write(out/'summary.csv',summary)
    pooled=[]
    for ds in base.DOMAINS:
        for p in r.COMPARISONS:
            xs=[x for x in rows if x['dataset']==ds and x['profile']==p]
            counts={k:sum(x[k] for x in xs) for k in ['R','U_count','T_lower','T_upper','exclusive_count','lost_count']}
            pooled.append(dict(dataset=ds,profile=p,**counts,pooled_U=counts['U_count']/counts['R'] if counts['R'] else None,
                nonempty_snapshots=sum(x['R']>0 for x in xs),empty_snapshots=sum(x['R']==0 for x in xs),
                unresolved=sum(not x['exact'] for x in xs)))
    base.csv_write(out/'pooled_counts.csv',pooled)
    intervals=[]
    for ds in base.DOMAINS:
        for p in ['Q-select','Q-search','M0+Q-select','M0+Q-search']:
            for metric in ['U_gain','T_gain_lower','T_vs_M0_D0_lower']:
                values=[x[metric] for x in seeds if x['dataset']==ds and x['profile']==p]
                intervals.append(dict(dataset=ds,profile=p,metric=metric,**base.bootstrap(values)))
    base.csv_write(out/'paired_confidence_intervals.csv',intervals)
    regressions=[x for x in rows if x['profile'] in r.NEW_PROFILES and x['R'] and
                 (x['U_gain'] < -1e-12 or x['T_gain_upper'] < -1e-12 or x['U_vs_D0'] < -1e-12)]
    base.csv_write(out/'all_regressions.csv',regressions) if regressions else (out/'all_regressions.csv').write_text('dataset,seed,strategy,batch,profile\n')
    exclusive=sorted({x['seed'] for x in rows if x['dataset']=='edocument' and x['profile']=='M0+Q-search' and x['exclusive_count']>0})
    main=next(x for x in summary if x['dataset']=='edocument' and x['profile']=='M0+Q-search')
    mainseeds=[x for x in seeds if x['dataset']=='edocument' and x['profile']=='M0+Q-search']
    positive=sum(x['T_gain_lower']>1e-12 for x in mainseeds)
    positive_d0=sum(x['T_vs_M0_D0_lower']>1e-12 for x in mainseeds)
    checks=dict(exclusive_seed_count=len(exclusive)>=2,mean_T_gain_vs_M0=main['T_gain_lower']>=.01-1e-12,
        positive_seed_count_vs_M0=positive>=4,mean_T_gain_vs_M0_D0=main['T_vs_M0_D0_lower']>1e-12,
        positive_seed_count_vs_M0_D0=positive_d0>=4,correctness=audit['status']=='passed')
    decision=dict(status='completed',main_profile='Q-search',checks=checks,eligible_to_propose_pipeline_pilot=all(checks.values()),
        mean_edocument_union_U_gain=main['U_gain'],mean_edocument_union_T_gain_lower=main['T_gain_lower'],
        mean_edocument_union_T_gain_upper=main['T_gain_upper'],mean_T_vs_M0_D0_lower=main['T_vs_M0_D0_lower'],
        exclusive_correct_edocument_seeds=exclusive,positive_T_seeds_vs_M0=positive,positive_T_seeds_vs_M0_D0=positive_d0,
        exact_comparisons=sum(x['exact'] for x in rows),unresolved=sum(not x['exact'] for x in rows),
        actual_recovery_measured=False,reviewer_calls=0,new_logs=0,new_seeds=0,workflow_adopted=False,default_changed=False)
    write(out/'decision.json',decision)
    generation=read(out/'generation_index.json');cost_rows=[];quality=[];witnesses=[]
    for g in generation['groups']:
        public=read(out/g['path']);ev=read(out/'evaluated'/f"{r.key(g)}.json.gz")
        direct=read(r.DIRECT/'evaluated'/f"{r.key(g)}.json.gz")
        for f,e in zip(public['frames'],ev['frames']):
            U0=set(map(tuple,e['M0_U']));Ud=union([set(map(tuple,c)) for c in direct['frames'][f['batch']]['comparisons']['M0+D']['valid_candidate_residual_rights']])
            for p,result in f['profiles'].items():
                a=result['scope_accounting'];cost_rows.append(dict(dataset=g['dataset'],seed=g['seed'],strategy=g['strategy'],
                    batch=f['batch'],profile=p,elapsed_seconds=result['elapsed_seconds'],**result['counters'],
                    **{k:v for k,v in a.items() if k!='native_semantic_cache'},
                    **{'native_'+k:v for k,v in a['native_semantic_cache'].items() if isinstance(v,(int,float))}))
                ts=e['proposal_evaluation'][p];ret=[x for x in ts if x['status']=='retained']
                quality.append(dict(dataset=g['dataset'],seed=g['seed'],strategy=g['strategy'],batch=f['batch'],profile=p,
                    proposals=len(ts),correct_proposals=sum(x['correct'] for x in ts),retained=len(ret),
                    correct_retained=sum(x['correct'] for x in ret),
                    mean_trial_new_allow=base.mean([x['new_allow_count'] for x in ts]),
                    mean_expansion_ratio=base.mean([x['expansion_ratio'] for x in ts]),
                    correct_proposal_rate=sum(x['correct'] for x in ts)/len(ts) if ts else None,
                    correct_retained_rate=sum(x['correct'] for x in ret)/len(ret) if ret else None))
                if p=='Q-search':
                    c_map={c['candidate_id']:c for c in result['candidates']}
                    for c in e['retained_evaluation'][p]:
                        if not c['correct']:continue
                        rights=set(map(tuple,c['residual_rights']));extra=rights-U0;newD=rights-Ud
                        if extra:
                            witnesses.append(dict(dataset=g['dataset'],seed=g['seed'],strategy=g['strategy'],batch=f['batch'],
                                candidate_id=c['candidate_id'],rule=c_map[c['candidate_id']]['rule'],
                                new_allow_count=c_map[c['candidate_id']]['new_allow_count'],
                                promoted_support=len(c_map[c['candidate_id']]['evidence_permissions']),
                                distinct_subjects=c_map[c['candidate_id']]['distinct_subjects'],
                                extra_outside_M0=len(extra),extra_outside_M0_D0=len(newD),examples=sorted(extra)[:20]))
    base.csv_write(out/'generation_costs.csv',cost_rows);base.csv_write(out/'proposal_quality.csv',quality)
    qsummary=[];csummary=[]
    for ds in base.DOMAINS:
        for p in r.NEW_PROFILES:
            qs=[x for x in quality if x['dataset']==ds and x['profile']==p]
            totals={k:sum(x[k] for x in qs) for k in ['proposals','correct_proposals','retained','correct_retained']}
            qsummary.append(dict(dataset=ds,profile=p,**totals,
                pooled_correct_proposal_rate=totals['correct_proposals']/totals['proposals'] if totals['proposals'] else None,
                pooled_correct_retained_rate=totals['correct_retained']/totals['retained'] if totals['retained'] else None,
                mean_trial_new_allow=base.mean([x['mean_trial_new_allow'] for x in qs]),
                mean_expansion_ratio=base.mean([x['mean_expansion_ratio'] for x in qs])))
            cs=[x for x in cost_rows if x['dataset']==ds and x['profile']==p]
            csummary.append(dict(dataset=ds,profile=p,**{k:sum(x.get(k,0) for x in cs) for k in
                ['elapsed_seconds','scope_lookup_seconds','materialize_seconds','initialization_seconds','scope_count_requests',
                 'scope_count_hits','scope_count_misses','policy_rows_counted','final_materializations','intersections',
                 'atoms_truncated','beam_states_dropped','semantic_duplicates']},
                proposal_cap_batches=sum(bool(x.get('proposal_budget_exhausted')) for x in cs),
                intersection_cap_batches=sum(bool(x.get('intersection_budget_exhausted')) for x in cs)))
    base.csv_write(out/'proposal_quality_summary.csv',qsummary);base.csv_write(out/'cost_summary.csv',csummary)
    witnesses.sort(key=lambda x:(-x['extra_outside_M0_D0'],-x['extra_outside_M0'],x['dataset'],x['seed'],x['strategy'],x['batch'],x['candidate_id']))
    write(out/'new_right_witnesses.json',dict(scope='Evaluator only; full rights in evaluated pool artifacts',cases=witnesses[:20],candidate_snapshot_witnesses=len(witnesses)))
    case=known_case(out);cost=read(out/'costs.json')
    pct=lambda x:'NA' if x is None else f'{100*x:.3f}%'
    lines=['# Thử tìm và ưu tiên rule có phạm vi được kiểm soát','',
        f'**Kết luận theo cửa đã khóa:** Q-search đủ điều kiện đề xuất thử toàn pipeline: **{decision["eligible_to_propose_pipeline_pilot"]}**. '
        f'ΔT K10 của M0+Q-search so M0 là **{100*main["T_gain_lower"]:.3f} điểm phần trăm**; '
        f'so M0+D0 là **{100*main["T_vs_M0_D0_lower"]:.3f} điểm phần trăm**. '
        'Đây là khả năng pool khi biết candidate nào đúng, chưa phải recovery thực tế.','',
        '432 snapshot lịch sử, ba domain, ba strategy, sáu seed31001–31006. M0 là đối chứng; chưa được xác lập là flow chính. '
        'Không gọi reviewer, sinh log, mở seed, chạy pipeline, đổi AHP hoặc mặc định.','',
        '## Thiết kế đã khóa','',
        'Q=d²/(|NewAllow|×(1+WSC)); d là số outstanding permission duy nhất được phủ. '
        'Q-select giữ nguyên đường tìm D0, chỉ đổi thứ tự proposal cuối. Q-search dùng Q cả khi giữ beam và chọn proposal. '
        'Giữ nguyên96 atom/action, tối đa4 điều kiện, beam8/mỗi hình dạng hai phía,65536 lượt mở rộng và128 proposal/batch. '
        'Sắp Q bằng phân số chính xác; hòa thì demand, promoted support và canonical key. Không xem quyền chưa quan sát là quyền sai.','',
        'Tham khảo ý tưởng cân bằng coverage/complexity/phạm vi ngoài log từ '
        '[Xu–Stoller](https://www3.cs.stonybrook.edu/~stoller/papers/1403.5715v4.pdf); công thức và prototype này không phải tái lập nguyên bản bài báo.','',
        '## U và trần K10','',
        '| Domain | Pool | U | T lower | T upper | ΔT so M0 | ΔT so M0+D0 |','|---|---|---:|---:|---:|---:|---:|']
    for x in summary:lines.append(f'| {x["dataset"]} | {x["profile"]} | {pct(x["U"])} | {pct(x["T_lower_coverage"])} | {pct(x["T_upper_coverage"])} | {pct(x["T_gain_lower"])} | {pct(x["T_vs_M0_D0_lower"])} |')
    lines+=['','Mean batch có residual → strategy trong seed → mean sáu seed. R rỗng giữ ô với tỷ lệ NA; pool rỗng với R khác rỗng có coverage0. '
        'Pooled counts/ratios được báo riêng. CI ghép cặp sáu seed, bootstrap10000 lần RNG42, chỉ thăm dò. '
        'Union giữ M0 nên không giảm U/T là hệ quả phép hợp; không dùng nó chứng minh bộ sinh đứng riêng thay được M0.','',
        '| Seed eDocument | ΔT M0+Q-search−M0 (pp) | ΔT M0+Q-search−(M0+D0) (pp) |', '|---|---:|---:|']
    for x in mainseeds:lines.append(f'| {x["seed"]} | {100*x["T_gain_lower"]:+.3f} | {100*x["T_vs_M0_D0_lower"]:+.3f} |')
    lines+=['',f'Quyền đúng mới ngoài M0 có ở{len(exclusive)}/6seed; ΔT dương so M0 ở{positive}/6seed và so M0+D0 ở{positive_d0}/6seed. '
        f'Có{decision["unresolved"]} ô chưa chứng minh tối ưu; không loại ô âm hoặc chưa giải xong.','',
        '## Proposal đúng và phạm vi','',
        '| Domain | Profile | Proposal đúng / thử | Candidate đúng / giữ | Mean NewAllow/proposal | Mean NewAllow/demand |',
        '|---|---|---:|---:|---:|---:|']
    for x in qsummary:lines.append(f'| {x["dataset"]} | {x["profile"]} | {x["correct_proposals"]}/{x["proposals"]} | {x["correct_retained"]}/{x["retained"]} | {x["mean_trial_new_allow"]:.2f} | {x["mean_expansion_ratio"]:.2f} |')
    lines+=['','Các counts gồm proposal/candidate×snapshot, có lặp giữa batch. Đây là hậu kiểm pool, **không phải review precision**. '
        'Phạm vi nhỏ hơn có thể giảm sai nhưng cũng có thể mất suy rộng đúng. Giữ đầy đủ phần mất đứng riêng và các ô giảm so D0.','',
        '## Quyền mới và case đã biết','']
    for w in witnesses[:4]:lines.append(f'- {w["dataset"]}/{w["seed"]}/{w["strategy"]}/batch{w["batch"]}, `{w["candidate_id"]}`: '
        f'{w["new_allow_count"]} NewAllow hợp lệ; {w["extra_outside_M0"]} residual ngoài M0, '
        f'{w["extra_outside_M0_D0"]} ngoài cả M0+D0; {w["distinct_subjects"]} subject hỗ trợ. Rule và ví dụ quyền trong witness JSON.')
    if not witnesses:lines.append('Q-search không tạo witness quyền đúng mới ngoài M0.')
    lines+=['','Case eDocument/31001/diverse/batch6, hậu kiểm biểu thức tham chiếu đã biết:','',
        '| Target/action | D0 đã đề xuất | Q-select | Q-search |', '|---|---|---|---|']
    for x in case['rows']:lines.append(f'| {x["rule"]["rule_id"]}/{x["action"]} | {x["D0_exact_expression_proposed"]} | '
        f'{x["profiles"]["Q-select"]["exact_expression_status"]} | {x["profiles"]["Q-search"]["exact_expression_status"]} |')
    lines+=['','Không bắt buộc khôi phục đúng biểu thức tham chiếu; case JSON đo cả quyền tương ứng được correct-pool khác phủ. '
        'Reference chỉ dùng sau generation, không được dùng chọn atom hoặc sửa Q/caps.','',
        '## Chi phí và kiểm chứng','',
        f'Tổng shadow serial {cost["total_shadow_seconds"]:.3f}s; generation stage {cost["generation_stage_seconds"]:.3f}s, '
        f'evaluation stage {cost["evaluation_stage_seconds"]:.3f}s. Peak RSS toàn process {cost["peak_shadow_process_rss_kib"]}KiB, '
        'gồm lưu/đọc trace và evaluator; không phải RAM riêng bộ sinh. Chi phí verification báo riêng.','',
        '| Domain | Profile | Generator(s) | Scope lookup(s) | Lượt đếm phạm vi | Materialize | Proposal-cap batch |',
        '|---|---|---:|---:|---:|---:|---:|']
    for x in csummary:lines.append(f'| {x["dataset"]} | {x["profile"]} | {x["elapsed_seconds"]:.3f} | {x["scope_lookup_seconds"]:.3f} | {x["scope_count_requests"]} | {x["final_materializations"]} | {x["proposal_cap_batches"]} |')
    lines+=['','Đếm phạm vi của trạng thái tìm kiếm là chi phí thuật toán, dù không phải proposal hoặc feedback. '
        'Cùng trần128 không có nghĩa cùng compute với D0/M0. Timing này không phải benchmark pipeline và không dùng để tuyên bố speedup.','',
        f'D0 replay đủ432 snapshot đã khớp candidate/proposal order/Sem/counters trước freeze. '
        f'Audit độc lập: **{audit["status"]}**; bitset, support, Q/ranking, witness, budget và toàn bộ NewAllow đã được kiểm tra. '
        'Q-select có atom/đường tìm khớp D0; Q-search có atom khớp D0.','',
        '[Protocol](protocol.json), [preflight](preflight_audit.json), [tests](unit_tests.log), [hashes](input_hashes.json), '
        '[D0 replay](d0_replay.json), [snapshot comparison](snapshot_comparison.csv), [từng seed](seed_metrics.csv), '
        '[pooled riêng](pooled_counts.csv), [CI](paired_confidence_intervals.csv), [proposal quality](proposal_quality_summary.csv), '
        '[regressions](all_regressions.csv), [witnesses](new_right_witnesses.json), [case](known_case_readback.json), '
        '[costs](costs.json), [scope/cache từng batch](generation_costs.csv), [audit](independent_audit.json).','',
        '**Giới hạn và điểm dừng:** sáu seed đã được phân tích nên đây là phát triển trên dữ liệu lịch sử. '
        'Grammar bốn điều kiện và các caps vẫn có thể bỏ lỡ rule khác, đặc biệt các biểu thức Workforce dài hơn. '
        'Chưa đo AHP/K10 thực tế, full/permission recovery, RP hay độ trễ của trajectory mới. '
        'Kết quả tích cực chỉ đủ đề xuất thử tiếp; chưa xác lập flow chính. Dừng sau báo cáo; không đổi mặc định hoặc Word/draw.io.','']
    (out/'BAO_CAO_SCOPE_SEARCH.md').write_text('\n'.join(lines))
    write(out/'completion.json',dict(status='completed',source_sha256=protocol['source_sha256'],snapshots=432,
        comparison_cells=3024,new_generator_calls=864,d0_preflight_calls=432,reviewer_calls=0,
        report_sha256=sha(out/'BAO_CAO_SCOPE_SEARCH.md'),workflow_adopted=False,default_changed=False))
    print(json.dumps(decision,indent=2),flush=True)
