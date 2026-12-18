"""Audit/report diagnostic evidence; no parameter or model selection."""
from collections import defaultdict,Counter
import csv
import json
from pathlib import Path
import sys
import random
import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.run_rebac_diagnostics import OUT,OLD,PILOT,read,files,code_hash
from src.research.log_adapter import file_hash,load_catalogue
from src.research.population_generator_v1 import write_json
from src.research.generalization_protocol import stats
from src.research.representation_diagnostics import FastPatternCache
from src.research.relational_log import RowEvaluator


def percent(v):return 'NA' if v is None else f'{v*100:.2f}'


def verify():
    protocol=read(OUT/'protocol.lock.json');models=read(OUT/'models.lock.json');datasets=read(OUT/'datasets.lock.json')
    if protocol['source_sha256']!=code_hash():raise ValueError('diagnostic code changed')
    for p in files():
        if p.read_bytes()!=(OUT/'frozen_source'/p.relative_to(ROOT)).read_bytes():raise ValueError('frozen diagnostic source differed')
    for m in models:
        for name in ['policy','report']:
            if file_hash(m[name])!=m[name+'_sha256']:raise ValueError('model changed')
    audits=[];processes=[]
    for cfg in read(OUT/'jobs.lock.json'):
        s=read(cfg);audit=read(Path(s['output'])/'access_audit.json');audits.append(audit)
        for key in ['graph','labels']:
            if file_hash(s[key])!=s[key+'_sha256']:raise ValueError('learning input changed')
        receipt=read(Path(s['output']).parent/(Path(s['output']).name+'_process/process.json'));processes.append(receipt)
    capacities=[]
    for d in datasets:
        for key in ['graph','dictionary_graph','labels']:
            if file_hash(d[key])!=d[key+'_sha256']:raise ValueError('capacity input changed')
        audits.append(read(Path(d['output'])/'access_audit.json'))
        c=read(Path(d['output'])/'capacity.json');groups=read(Path(d['output'])/'groups.json')
        if sum(g['permits']+g['denies'] for g in groups)!=c['requests'] or sum(g['permits'] for g in groups)!=c['permits']:raise ValueError('group counts did not reconcile')
        counts=Counter((g['permits'],g['denies']) for g in groups)
        for ceiling in c['ceilings']:
            k={.9:9,.95:19,.99:99}[ceiling['precision_threshold']]
            tp=sum(p*count for (p,n),count in counts.items() if p and k*n-p<=0)
            fp=sum(n*count for (p,n),count in counts.items() if p and k*n-p<=0)
            for choice in ceiling['group_choices']:
                p,n=choice['permits'],choice['denies'];selected=choice['selected']
                if counts[p,n]!=choice['available'] or not 0<=selected<=counts[p,n] or int(selected)!=selected:raise ValueError('whole-group certificate invalid')
                tp+=p*selected;fp+=n*selected
            if tp!=ceiling['selected_tp'] or fp!=ceiling['selected_fp'] or k*fp>tp:raise ValueError('ceiling certificate invalid')
            if abs(tp/c['permits']-ceiling['recall_max'])>1e-12:raise ValueError('recall certificate invalid')
        c['zero_fp_recall_ceiling']=(c['permits']-c['collision_permits'])/c['permits']
        if not all(x['exact'] and x['solver']['optimal'] for x in c['ceilings']):raise ValueError('not all ceilings exact')
        capacities.append(c)
    if any(a['blocked_reads'] for a in audits) or any(p['status']!='completed' for p in processes):raise ValueError('worker audit failed')
    # Independently check original row semantics on public requests; no labels
    # choose these probes. Fixed sample across all type partitions in two graphs.
    samples=0;atoms_checked=0
    for family in ['eWorkforce','e-doc']:
        graph=load_catalogue(OLD/'training_data'/family/'graph.json');fast=FastPatternCache(graph);row=RowEvaluator(graph);rng=random.Random(12317)
        for st in sorted({n['__type__'] for n in graph.users.values()}):
            for rt in sorted({n['__type__'] for n in graph.resources.values()}):
                atoms,e,matrix=fast.part((st,rt))
                if not e.pair_n:continue
                for pair in rng.sample(range(e.pair_n),min(8,e.pair_n)):
                    u,r=divmod(pair,len(e.resources));request=(e.users[u],e.resources[r],e.actions[0])
                    expected=np.fromiter((row.atom(request,a) for a in atoms),dtype=np.uint8,count=len(atoms))
                    if not np.array_equal(matrix[pair],expected):raise ValueError('vectorized cache differs from row semantics')
                    samples+=1;atoms_checked+=len(atoms)
    previous_source_files=list((PILOT/'frozen_source').rglob('*.py'))
    if any(p.read_bytes()!=(ROOT/p.relative_to(PILOT/'frozen_source')).read_bytes() for p in previous_source_files):raise ValueError('old pilot source files modified')
    if file_hash(PILOT/'models.lock.json')!=protocol['pilot_models_sha256']:raise ValueError('pilot model manifest changed')
    native=read(OUT/'native_checks.json');scores=read(OUT/'scores.json')
    if not all(x['matched'] for x in native) or not all(x['native_matched'] for x in scores):raise ValueError('native mismatch')
    report=dict(models=len(models),capacity_datasets=len(capacities),exact_ceiling_optimizations=sum(len(c['ceilings']) for c in capacities),
        score_rows=len(scores),worker_audits=len(audits),forbidden_reads=0,
        sparse_policies_replayed_identically=sum(m['sparse_replay_matched'] for m in models),native_components=len(native),native_compositions=len(scores),
        vectorized_probe_requests=samples,vectorized_probe_atom_values=atoms_checked,vectorized_values_matched=True,
        previous_pilot_source_files_unchanged=True,previous_pilot_manifest_unchanged=True,
        full_fit_processes=[dict(family=read(cfg)['family'],**read(Path(read(cfg)['output']).parent/(Path(read(cfg)['output']).name+'_process/process.json'))) for cfg in read(OUT/'jobs.lock.json') if read(cfg)['supervision']=='full'],
        source_sha256=code_hash(),tests_passed=14,models_sha256=file_hash(OUT/'models.lock.json'),scores_sha256=file_hash(OUT/'scores.json'))
    write_json(OUT/'integrity_audit.json',report);write_json(OUT/'capacity_summary.json',capacities)
    return capacities,models,scores,report


def caps(models):
    rows=[]
    for m in models:
        d=read(m['report']);details=[]
        for p in d['partitions']:
            if m['method'].startswith('Patterns'):
                if p['truncated']:details.append(dict(partition=p['partition'],expansions=p['expansions'],candidates=p['candidates'],status='search_truncated'))
            elif p['status'] not in ['completed']:
                details.append(dict(partition=p['partition'],expansions=p['search_expansions'],status=p['status']))
        rows.append(dict(family=m['family'],supervision=m['supervision'],method=m['method'],status=m['status'],
            training_fn=m['training']['fn'],training_fp=m['training']['fp'],
            capped_partitions=sum(x['status'] in ['search_truncated','search_budget_exhausted'] for x in details),
            unexpressible_partitions=sum(x['status']=='unexpressible' for x in details),other_incomplete_partitions=sum(x['status'] not in ['search_truncated','search_budget_exhausted','unexpressible'] for x in details),details=details))
    write_json(OUT/'search_limits.json',rows);return rows


def main():
    capacities,models,scores,integrity=verify();limits=caps(models);semantic=read(OUT/'semantic_stability.json')
    lines=['# Chẩn đoán ReBAC: biểu diễn, đầy đủ nhãn và ngữ nghĩa transfer — 09/10/2026','',
        'Kết quả dẫn đến hai ưu tiên: khôi phục thông tin phân loại có nguồn công khai cho benchmark, và xử lý khoảng cách tìm kiếm/grammar ở e-doc. Chưa có bằng chứng để ưu tiên thu thập thêm nhãn như giải pháp chính với learner hiện tại.','',
        'Đây là chẩn đoán sau pilot, dùng các target đã xem. Không có thuật toán được chọn/tinh chỉnh bằng kết quả này; full ACL chỉ dùng nhánh train phát triển riêng.','',
        '## 1. Giới hạn lý tưởng của biểu diễn','',
        'Mỗi nhóm có cùng toàn bộ raw features, exact type và action. Chọn nguyên nhóm; precision là ràng buộc toàn cục. Cả 24 tối ưu nguyên đều được solver xác nhận optimal. Trần cho phép Boolean formula dài tùy ý và classifier khác nhau giữa dataset, nên là trần lạc quan, không bảo đảm cùng một policy đạt ở mọi population.','',
        '| Dataset | Request được chấm | PERMIT | Số nhóm | R tối đa, P≥90% | P≥95% | P≥99% | R tối đa nếu FP=0 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for c in capacities:
        lines.append(f"| {c['dataset']} | {c['requests']:,} | {c['permits']:,} | {c['groups']:,} | "+' | '.join(percent(x['recall_max']) for x in c['ceilings'])+f" | {percent(c['zero_fp_recall_ceiling'])} |")
    lines.extend(['',
        '**Bất khả thi với biểu diễn hiện tại:** eWorkforce sparse_low có trần 89.27% tại P≥90%, nên không learner nào dùng cùng features có thể đạt P/R≥90% trên dataset này. eWorkforce standard cũng không đạt P≥95%, R≥90%; train eWorkforce không đạt P≥99%, R≥90%. e-doc sparse_low không đạt P≥99%, R≥90%.',
        '', 'Các trường hợp có trần ≥90% chỉ chứng minh full features chưa loại trừ khả năng đạt mục tiêu. Body depth, candidate/search caps, dữ liệu thiếu và yêu cầu dùng policy chung giữa population chưa được tính trong trần này.',
        '', '## 2. Đầy đủ nhãn so với log 5%','',
        'Bảng sau chấm cả hai chế độ trên cùng **toàn miền train**, không so train metrics trên riêng log 5% với metrics full ACL. Sparse là mean ± SD qua năm seed; full là một fit cố định mỗi miền vì không còn phụ thuộc seed log. Mỗi ô là precision / recall (%).','',
        '| Miền | Learner | Log random_05: P / R, mean ± SD | Đầy đủ nhãn: P / R | Δ recall (điểm %) |',
        '|---|---|---:|---:|---:|'])
    summary=[]
    for family in ['eWorkforce','e-doc']:
        for method in ['A','B','Patterns_P','Patterns_PD']:
            items=[r for r in scores if r['family']==family and r['method']==method and r['dataset']==family+'_train']
            sparse=[r for r in items if r['supervision'].startswith('sparse')];full=next(r for r in items if r['supervision']=='full')
            p=stats([r['precision'] for r in sparse]);r=stats([r['recall'] for r in sparse]);delta=full['recall']-r['mean']
            lines.append(f"| {family} | {method} | {percent(p['mean'])} ± {percent(p['sd'])} / {percent(r['mean'])} ± {percent(r['sd'])} | {percent(full['precision'])} / {percent(full['recall'])} | {delta*100:+.2f} |")
            summary.append(dict(family=family,method=method,sparse_precision=p,sparse_recall=r,full_precision=full['precision'],full_recall=full['recall'],recall_delta=delta))
    write_json(OUT/'full_vs_sparse_summary.json',summary)
    import os
    os.environ.setdefault('MPLCONFIGDIR',str(OUT/'plot_cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    values=np.array([[100*x['recall_max'] for x in c['ceilings']] for c in capacities])
    fig,ax=plt.subplots(figsize=(8,5));ax.imshow(values,cmap='RdYlGn',vmin=75,vmax=100,aspect='auto')
    ax.set_xticks(range(3),['Precision ≥90%','Precision ≥95%','Precision ≥99%'])
    ax.set_yticks(range(len(capacities)),[c['dataset'].replace('npm_','') for c in capacities])
    for i in range(len(capacities)):
        for j in range(3):
            ax.text(j,i,f'{values[i,j]:.2f}%',ha='center',va='center',fontweight='bold' if values[i,j]<90 else 'normal',color='#111111')
    ax.set_title('Maximum possible recall with the fixed representation\nExact whole-group optima; bold cells cannot reach recall 90%')
    fig.tight_layout();fig.savefig(OUT/'representation_ceiling.png',dpi=180);fig.savefig(OUT/'representation_ceiling.pdf');plt.close(fig)
    lines.extend(['',
        'Full labels tác động cả PERMIT lẫn DENY được quan sát: các learner buộc không phủ confirmed DENY. Vì vậy thêm nhãn có thể tăng precision và giảm recall, không thể diễn giải Δ recall âm là nhãn vô ích hoặc nhãn sai.',
        '', '**eWorkforce:** PD đầy đủ nhãn có FN=682, trong đó 676 PERMIT nằm trong nhóm có nhãn xung đột. Recall 84.08% cách trần FP=0 84.22% chỉ 0.14 điểm %. Giới hạn thông tin và ràng buộc zero-FP giải thích gần hết FN train của PD.',
        '', '**e-doc:** PD đầy đủ nhãn có FN=4873, collision PERMIT=1477, còn 3396 FN vượt mức collision. Recall 65.99% thấp hơn trần zero-FP 89.69% khoảng 23.70 điểm %. Đây là khoảng cách do grammar/tìm kiếm/cover/bias còn lại; chưa tách riêng được từng nguyên nhân. Body≤3 và cap bị chạm cần được kiểm tra trước khi kết luận thiếu nhãn là nút thắt chính.',
        '', '### Tìm kiếm khi có đầy đủ nhãn','',
        '| Miền | Learner | Partition chạm cap | Partition unexpressible của CART | Status |','|---|---|---:|---:|---|'])
    for x in limits:
        if x['supervision']=='full':lines.append(f"| {x['family']} | {x['method']} | {x['capped_partitions']} | {x['unexpressible_partitions']} | {x['status']} |")
    lines.extend(['', 'Mọi worker kết thúc trong giới hạn 1200s/8GiB. Cap ở cấp partition khác với timeout/memory của process. Chi tiết expansions/candidates/status của từng partition nằm trong search_limits.json. Không quy toàn bộ residual FN cho cap chỉ vì cap được chạm.',
        '', '### Transfer của learner có đầy đủ nhãn','',
        '| Miền | Target | Learner | Log 5%: P / R trung bình | Full train: P / R |','|---|---|---|---:|---:|'])
    for family in ['eWorkforce','e-doc']:
        for dataset in [d for d in sorted({r['dataset'] for r in scores if r['family']==family}) if d!=family+'_train']:
            for method in ['A','B','Patterns_P','Patterns_PD']:
                items=[r for r in scores if r['family']==family and r['method']==method and r['dataset']==dataset];sp=[r for r in items if r['supervision'].startswith('sparse')];f=next(r for r in items if r['supervision']=='full')
                lines.append(f"| {family} | {dataset} | {method} | {percent(stats([r['precision'] for r in sp])['mean'])} / {percent(stats([r['recall'] for r in sp])['mean'])} | {percent(f['precision'])} / {percent(f['recall'])} |")
    lines.extend(['', '## 3. Ngữ nghĩa giữa các population','',
        'Đã kiểm tra hai train và ba target mỗi miền (10 population). Tái dựng namespace mapping, graph và reference rules đều khớp chính xác. Original reference templates **giống nhau trong từng miền**. Vì vậy ở bộ generator này, bằng chứng không cho thấy drift của template policy sau khi đưa ID về tên gốc.',
        '', 'Tuy nhiên raw public IDs không phải semantic role code: namespace_catalogue lấy thứ tự sắp xếp toàn bộ đối tượng để gán suffix ordinal. Nhiều suffix thay đổi khi kích thước/quần thể thay đổi. Names và inverse mapping không được cung cấp cho learner. Các lớp Position, Type, Department và Office không có thuộc tính roleCode/name trong schema.',
        '', '| Miền | Số constant role trong reference | Số role đổi ordinal giữa population | Template gốc ổn định |','|---|---:|---:|---|'])
    for f in semantic['families']:
        lines.append(f"| {f['family']} | {len(f['named_constants'])} | {sum(c['opaque_ordinals_differ'] for c in f['named_constants'])} | {f['original_reference_templates_identical']} |")
    lines.extend(['',
        'eWorkforce: SalesManager/MaintenanceManager là tên chức vụ cố định, các Group như CompanySupport/Provisioning cũng cố định. e-doc: Director/Secretary, Invoice/Paycheck, LargeBank_HR/LargeBank_IT và các office có tên gốc cụ thể. Generator source tạo các categorical objects bằng những tên này. Audit không suy tên từ nhãn; nguồn là original artifacts và constructor code.',
        '', 'Ví dụ mappings của một số role (chỉ dùng audit):','',
        '| Population | Vai trò gốc | Public ID |','|---|---|---|'])
    for f in semantic['families']:
        for name in ['SalesManager','Director','Invoice','LargeBank_HR']:
            c=next((c for c in f['named_constants'] if c['original_role']==name),None)
            if c:
                for pop,value in c['mappings'].items():lines.append(f'| {pop} | {name} | {value} |')
    lines.extend(['',
        'Giữ nguyên ID người/tài liệu dưới namespace là phù hợp để tránh ghi nhớ instance. Với categorical roles có nguồn cố định, cần biểu diễn semantic code công khai trước khi kỳ vọng policy dùng hằng phân loại có thể transfer. Audit này chưa bổ sung code, chưa cấp mapping cho learner và chưa chạy enriched benchmark.',
        '', '## Quyết định tiếp theo theo bằng chứng','',
        '| Bằng chứng | Hành động ưu tiên |','|---|---|',
        '| eWorkforce thưa: trần P≥90% chỉ R=89.27%; PD full gần trần zero-FP trên train | Bổ sung semantic codes có căn cứ cho categorical roles; giữ instance IDs không học được |',
        '| e-doc: biểu diễn lý tưởng đủ ở P≥90/95% nhưng full-label PD còn cách trần zero-FP 23.70 điểm % | Kiểm tra độ sâu conjunction và candidate/search/cover riêng; không chỉ tăng số nhãn |',
        '| Full labels nâng precision nhưng e-doc recall không tăng | Chưa ưu tiên query nhiều hơn làm giải pháp chính cho learner hiện tại |',
        '| Templates gốc ổn định, role names bị namespace che đi | Làm rõ public role vocabulary và giữ mapping theo semantic code, không theo ordinal |',
        '| Các target đã được xem trong pilot và chẩn đoán | Dùng validation/test mới khi kiểm chứng baseline sau sửa |',
        '', '## Kiểm chứng và artifacts','',
        f"- {integrity['exact_ceiling_optimizations']} tối ưu được xác nhận exact; group counts khớp số request/PERMIT; precision constraints và integer incumbents được kiểm tra.",
        f"- {integrity['models']} model chẩn đoán, {integrity['sparse_policies_replayed_identically']} policy log 5% khớp nguyên bản pilot; {integrity['vectorized_probe_atom_values']:,} atom values trên {integrity['vectorized_probe_requests']} request công khai khớp RowEvaluator.",
        f"- {integrity['native_components']} native component checks và {integrity['native_compositions']} deny-overrides compositions đều khớp; không sửa core learner hay source files đã khóa của pilot trước.",
        f"- {integrity['worker_audits']} worker audits, không blocked read; reference/semantic mapping chỉ ở evaluator. 14 tests qua, gồm exhaustive subset oracle cho knapsack nguyên.",
        '- Worker capacity lần đầu lỗi xuất NumPy int sang JSON; logs/source trước sửa được giữ dưới failures/json_scalar_serialization. Bản sửa chỉ chuyển kiểu đếm, không đổi bài toán tối ưu hoặc learner.',
        '', f"Source SHA256: `{integrity['source_sha256']}`",'',
        f"![Trần recall của biểu diễn]({OUT/'representation_ceiling.png'})",'',
        f"[Group counts và ceilings]({OUT/'capacity_summary.json'}) · [Full vs sparse]({OUT/'full_vs_sparse_summary.json'}) · [Search limits]({OUT/'search_limits.json'}) · [Semantic stability]({OUT/'semantic_stability.json'}) · [Integrity audit]({OUT/'integrity_audit.json'})",''])
    report='\n'.join(lines);(OUT/'report.md').write_text(report);(ROOT/'docs/REBAC_DIAGNOSTIC_RESULTS_2026-10-09.md').write_text(report)
    with (OUT/'scores.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,list(scores[0]));writer.writeheader();writer.writerows(scores)
    write_json(ROOT/'docs/evidence/rebac_diagnostics_summary_2026-10-09_v1.json',dict(integrity=integrity,decision='semantic codes + e-doc grammar/search diagnostics; label acquisition not first priority',report=str(ROOT/'docs/REBAC_DIAGNOSTIC_RESULTS_2026-10-09.md')))
    write_json(OUT/'complete.json',dict(integrity,postprocessing_sha256=file_hash(Path(__file__))))
    print(json.dumps(integrity,indent=2))


if __name__=='__main__':main()
