"""Independent reporting audit; never selects or modifies a learned policy."""
from collections import Counter,defaultdict
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.run_recovery_wsc import OUT,OLD,read
from experiments.report_recovery_wsc import paired
from src.research.log_adapter import load_catalogue,file_hash
from src.research.evaluate import Evaluator
from src.research.population_generator_v1 import write_json


def main():
    complete=read(OUT/'complete.json');models=read(OUT/'models.lock.json')
    processes=read(OUT/'fit_processes.json');source=read(OUT/'source_scores.json')
    test=read(OUT/'test_scores.json');selected=read(OUT/'selected_results.json')
    manifest=read(OLD/'population_manifest.lock.json')['populations']
    domains=[]
    for family in ['eWorkforce','e-doc']:
        g=load_catalogue(OUT/'inputs'/family/'R0/graph.json');e=Evaluator(g)
        expected=[]
        for entry in [x for x in manifest if x['family']==family and x['role']=='train']:
            local=load_catalogue(OLD/'populations'/entry['id']/'graph.json')
            u=np.array([e.ui[s] for s in local.users],dtype=np.int64)
            r=np.array([e.ri[t] for t in local.resources],dtype=np.int64)
            expected.append(((u[:,None]*len(e.resources)+r[None,:]).reshape(-1,1)*len(e.actions)+np.arange(len(e.actions))).ravel())
        expected=np.sort(np.concatenate(expected))
        data=np.load(OUT/'inputs'/family/'R0/full_labels.npz')
        if not np.array_equal(data['indexes'],expected):raise ValueError('cross-population or missing train request')
        if not np.array_equal(data['indexes'],np.load(OUT/'inputs'/family/'R1/full_labels.npz')['indexes']):raise ValueError('representations have different train domains')
        domains.append(dict(family=family,requests=len(expected),cross_requests_excluded=e.n-len(expected),matched=True))
    solver=Counter();search_fits=Counter();resource=Counter(p['status'] for p in processes)
    for m in models:
        report=read(m['report']);receipt=report['solver']
        solver['policy_outputs']+=1;solver['fixed_pool_optimal']+=int(bool(receipt.get('optimal')))
        solver['coverage_proven']+=int(bool(receipt.get('coverage_optimal')))
        solver['wsc_proven']+=int(bool(receipt.get('wsc_optimal')))
        solver['solver_time_limit_calls']+=sum(c['status']==1 for c in receipt.get('solver_calls',[]))
        solver['outputs_with_solver_time_limit']+=int(any(c['status']==1 for c in receipt.get('solver_calls',[])))
    timings=defaultdict(list)
    for p in processes:
        spec=read(p['config']);key=(spec['family'],spec['representation'],spec['method'],spec['body'],'full' if spec['supervision']=='full' else 'sparse_05')
        timings[key].append(p)
        report=Path(spec['output'])/'candidate_receipt.json'
        if report.exists():
            search=read(report)['partitions']
            search_fits['candidate_fits']+=1
            search_fits['fits_with_search_limits']+=int(any(x['search'].get('truncated',False) or x['search'].get('initial',{}).get('truncated',False) or x['search'].get('initial_breadth_truncated',False) for x in search))
    runtime=[dict(zip(['family','representation','method','body','supervision'],key),
        fits=len(items),mean_seconds=float(np.mean([p['wall_seconds'] for p in items])),
        max_seconds=max(p['wall_seconds'] for p in items),peak_gib=max(p['peak_rss_bytes'] for p in items)/1024**3,
        noncompleted=sum(p['status']!='completed' for p in items)) for key,items in sorted(timings.items())]
    decomposition=[]
    capacities=read(OUT/'capacity_summary.json')
    for family in ['eWorkforce','e-doc']:
        for rep in ['R0','R1']:
            capacity=next(c for c in capacities if c['family']==family and c['role']=='development_train' and c['representation']==rep)
            ceiling=(capacity['permits']-capacity['collision_permits'])/capacity['permits']
            for method,body in [('Patterns_P',3),('Patterns_opt',3),('Failure_old',3),('Failure_old',6),('Witness_opt',3),('Witness_opt',6)]:
                path=OUT/'fits'/f'{family}_{rep}_full_{method}_b{body}'/'candidate_receipt.json'
                full=[r for r in source if r['family']==family and r['representation']==rep and r['method']==method and r['body']==body and r['supervision']=='full' and r['budget'] is None and r['scope']=='universe']
                if not path.exists() or not full:
                    decomposition.append(dict(family=family,representation=rep,method=method,body=body,status='missing_resource_outcome'));continue
                candidate=read(path);union_recall=candidate['union_positive']/capacity['permits'];model=full[0]
                if union_recall>ceiling+1e-9:raise ValueError('consistent candidate union exceeds zero-FP representation ceiling')
                decomposition.append(dict(family=family,representation=rep,method=method,body=body,status='measured',
                    zero_fp_representation_ceiling=ceiling,candidate_union_recall=union_recall,
                    unbounded_policy_recall=model['recall'],wsc=model['wsc'],
                    representation_to_candidates_gap=ceiling-union_recall,candidates_to_cover_gap=union_recall-model['recall']))
    comparisons=[]
    component_contrasts=[]
    for family in ['eWorkforce','e-doc']:
        def fixed(method,body=3):return [r for r in test if r['family']==family and r['representation']=='R1' and r['method']==method and r['body']==body and r['budget']==256 and r['supervision']!='full']
        component_contrasts.append(dict(family=family,contrast='candidate search; same MILP selector, R1/body3/WSC256',
            recall_delta=paired(fixed('Witness_opt'),fixed('Patterns_opt'),'recall'),
            precision_delta=paired(fixed('Witness_opt'),fixed('Patterns_opt'),'precision')))
        component_contrasts.append(dict(family=family,contrast='body6 minus body3; same Witness selector, R1/WSC256',
            recall_delta=paired(fixed('Witness_opt',6),fixed('Witness_opt'),'recall'),
            precision_delta=paired(fixed('Witness_opt',6),fixed('Witness_opt'),'precision')))
    precision_sensitivity=[]
    for choice in selected:
        cells=[r for r in test if r['policy'] in choice['policies']]
        precision_sensitivity.append(dict(**{k:choice[k] for k in ['family','representation','method','body','status']},
            cells=len(cells),independent_populations=len({r['population'] for r in cells}),
            thresholds=[dict(precision=p,met_cells=sum(r['precision'] is not None and r['precision']>=p for r in cells),
                p_and_r90_cells=sum(r['precision'] is not None and r['precision']>=p and r['recall'] is not None and r['recall']>=.9 for r in cells),
                all_cells_met=bool(cells) and all(r['precision'] is not None and r['precision']>=p for r in cells)) for p in [.9,.95,.99]],
            selection_unchanged=True))
    for family in ['eWorkforce','e-doc']:
        new=next(x for x in selected if x['family']==family and x['representation']=='R1' and x['method']=='Witness_opt' and x['body']==3)
        left=[r for r in test if r['policy'] in new['policies']]
        for method in ['A','B','Patterns_P','Failure_old','Patterns_opt']:
            old=next(x for x in selected if x['family']==family and x['representation']=='R1' and x['method']==method and x['body']==3)
            right=[r for r in test if r['policy'] in old['policies']]
            comparisons.append(dict(family=family,baseline=method,contrast='validation-selected policies; budgets may differ, not a same-WSC causal contrast',
                new_wsc=new.get('wsc'),baseline_wsc=old.get('wsc'),new_all_p90=new['test_all_p90'],baseline_all_p90=old['test_all_p90'],
                recall_delta=paired(left,right,'recall')))
    native_source=read(OUT/'native_source_checks.json');native_target=[read(p) for p in (OUT/'native_selected').glob('*/*/*/matched.json')]
    if not all(x['matched'] for x in [*native_source,*native_target]):raise ValueError('native mismatch')
    precision_rows=[*source,*read(OUT/'validation_scores.json'),*test]
    primary_complete=all(len([r for r in test if r['family']==f and r['representation']=='R1' and r['method']==m and r['body']==3 and r['budget']==256 and r['supervision']!='full'])==45 for f in ['eWorkforce','e-doc'] for m in ['Patterns_P','Witness_opt'])
    result=dict(report_sha256=file_hash(OUT/'report.md'),complete=complete,train_domains=domains,resource_status=dict(resource),
        solver=dict(solver),search=dict(search_fits),runtime=runtime,selected_comparisons=comparisons,component_contrasts=component_contrasts,decomposition=decomposition,precision_sensitivity=precision_sensitivity,
        native_source_model_checks=len(native_source),native_selected_target_checks=len(native_target),
        primary_contrast_has_all_45_seed_population_cells=primary_complete,
        undefined_precision_all_scores=sum(r['precision'] is None for r in precision_rows),
        undefined_precision_empty_domain=sum(r['precision'] is None and r['universe']==0 for r in precision_rows),
        undefined_precision_nonempty_domain=sum(r['precision'] is None and r['universe']>0 for r in precision_rows),
        exact_recovery_test_rows=sum(r['exact_recovery'] for r in test),
        selected_test_exact_recovery_rows=sum(r['exact_recovery'] for r in test if any(r['policy'] in c['policies'] for c in selected)))
    result['runtime_compatibility_repair']=read(OUT/'runtime_compatibility_repair.json') if (OUT/'runtime_compatibility_repair.json').exists() else None
    write_json(OUT/'independent_audit.json',result)
    def pct(value):return 'NA' if value is None else f'{100*value:.2f}'
    lines=['# Đánh giá bổ sung pilot recovery–WSC','',
        'Bảng này dùng toàn bộ lựa chọn đã khóa bằng validation. Không chọn lại policy hay điểm WSC bằng nhãn test.',
        '',f'Hoàn thành {len(processes)} lượt fit; trạng thái tài nguyên: {dict(resource)}.',
        'Một lượt phát triển lỗi khi ghi bitset lớn được lưu riêng trong development_repairs; chạy lại sau sửa môi trường tuần tự hóa, không thay learner hoặc nhãn.',
        f'{solver["fixed_pool_optimal"]}/{len(models)} đầu ra được chứng nhận tối ưu trên bộ ứng viên cố định; {solver["outputs_with_solver_time_limit"]} đầu ra có ít nhất một lần solver chạm giới hạn thời gian.',
        f'{search_fits["fits_with_search_limits"]}/{search_fits["candidate_fits"]} lượt sinh ứng viên chạm giới hạn. Không có chứng nhận đầy đủ grammar trên benchmark lớn.',
        '', '## Phân rã trên train đầy đủ nhãn, zero-FP','',
        '| Miền | Biểu diễn | Method/body | Trần biểu diễn R | Union ứng viên R | Policy không chặn WSC R | WSC |',
        '|---|---|---|---:|---:|---:|---:|']
    for c in decomposition:
        lines.append(f'| {c["family"]} | {c["representation"]} | {c["method"]}/{c["body"]} | {pct(c.get("zero_fp_representation_ceiling"))} | {pct(c.get("candidate_union_recall"))} | {pct(c.get("unbounded_policy_recall"))} | {c.get("wsc","NA")} |')
    lines+=['','Chênh lệch trần biểu diễn–union ứng viên thuộc grammar hoặc tìm kiếm chưa đầy đủ; chưa thể tách hết hai nguyên nhân trên benchmark lớn. Chênh lệch union–policy thuộc chọn luật. Tối ưu chọn luật không thể vượt union ứng viên cố định.',
        '', '## Ablation ở điểm WSC256 đã chốt','']
    for c in component_contrasts:
        d=c['recall_delta'];lines.append(f'- {c["family"]}, {c["contrast"]}: ΔR {pct(d["mean"])} điểm %, CI ghép cặp 95% [{pct(d["low"])}, {pct(d["high"])}].')
    lines+=[
        '', '## So với các đối chứng mạnh','',
        '| Miền | Đối chứng | Δ recall (điểm %) và CI 95% | WSC mới / đối chứng | Tất cả ô test P≥90% (mới / đối chứng) |',
        '|---|---|---|---|---|']
    for c in comparisons:
        d=c['recall_delta'];lines.append(f'| {c["family"]} | {c["baseline"]} | {pct(d["mean"])} [{pct(d["low"])}, {pct(d["high"])}] | {c["new_wsc"]} / {c["baseline_wsc"]} | {c["new_all_p90"]} / {c["baseline_all_p90"]} |')
    lines+=['','Các điểm trên được chọn độc lập bằng validation nên có thể khác ngân sách. Chỉ tương phản đã khóa tại WSC256 dùng để kết luận cải thiện recall tại cùng ngân sách; thắng Patterns_P chưa đủ để khẳng định vượt CART, beam hoặc tìm kiếm cũ.',
        '', '## Độ nhạy precision trên chính policy đã khóa','',
        'Đếm ô seed/population đạt ngưỡng, không chọn lại policy cho P95/P99 bằng nhãn test. Các ô dùng chung population không độc lập.',
        '', '| Miền | Biểu diễn | Method/body | Số ô | P90 | P95 | P99 |',
        '|---|---|---|---:|---:|---:|---:|']
    for c in precision_sensitivity:
        lines.append(f'| {c["family"]} | {c["representation"]} | {c["method"]}/{c["body"]} | {c["cells"]} | '+ ' | '.join(str(t['met_cells']) for t in c['thresholds'])+' |')
    lines+=[
        '', '## Chi phí fit, gồm toàn bộ đường WSC','',
        '| Miền | Biểu diễn | Phương pháp/body | Nhãn | Số lượt | Thời gian TB (s) | RSS lớn nhất (GiB) |',
        '|---|---|---|---|---:|---:|---:|']
    for r in runtime:lines.append(f'| {r["family"]} | {r["representation"]} | {r["method"]}/{r["body"]} | {r["supervision"]} | {r["fits"]} | {r["mean_seconds"]:.2f} | {r["peak_gib"]:.3f} |')
    lines+=['','## Kiểm tra độc lập','',
        f'- Miền train khớp đúng hợp request trong từng population: {domains}.',
        f'- Native ORAL khớp Python ở {len(native_source)} đầu ra nguồn và {len(native_target)} phép kiểm tra policy đã chọn trên test.',
        f'- Precision không xác định: {result["undefined_precision_all_scores"]} dòng; exact recovery trên toàn bộ đường test: {result["exact_recovery_test_rows"]} dòng. Chỉ {result["selected_test_exact_recovery_rows"]} dòng exact recovery thuộc policy được chọn trước test.',
        f'- Trong các dòng precision không xác định, {result["undefined_precision_empty_domain"]} dòng có miền chấm rỗng (ví dụ full-label/unlogged); {result["undefined_precision_nonempty_domain"]} dòng có miền không rỗng nhưng không cấp quyền.',
        f'- Tương phản chính có đủ 45 ô seed/population ở mỗi miền/phương pháp: {primary_complete}. Thiếu ô do resource failure thì không xác nhận mốc đầu tư từ so sánh chưa đầy đủ.',
        '- Thời gian/giới hạn solver được lưu trong từng report; một nghiệm khả thi sau timeout không được gắn chứng nhận tối ưu.',
        '- Các seed log được lấy trung bình trong population trước khi bootstrap. CI còn mang tính thăm dò trên hai template tổng hợp.']
    text='\n'.join(lines)+'\n';(OUT/'audit_report.md').write_text(text)
    (ROOT/'docs/REBAC_RECOVERY_WSC_AUDIT_2026-10-10.md').write_text(text)
    print(json.dumps(dict(resource=resource,solver=solver,search=search_fits),ensure_ascii=False))


if __name__=='__main__':main()
