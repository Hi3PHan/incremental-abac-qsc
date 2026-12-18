"""Reproducible reports from immutable JSON balanced-study ledgers."""
from __future__ import annotations
import argparse
import ast
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.incremental.json_balanced import CatalogueSemantics
from src.incremental.json_mining import encode_entities, write_json, read_document
from src.incremental.policy import PolicyRule
from src.incremental.json_survival import kaplan_meier
from experiments.evaluate_json_balanced import DEV, CONFIRM, macro


def previous_diagnosis():
    root=ROOT/'outputs/json_improvement_confirmation_20261024'
    cat=read_document(root/'catalogue.json')
    semantics=CatalogueSemantics(encode_entities(cat['subjects'],'uid'),encode_entities(cat['objects'],'rid'))
    total=Counter();byseed={};review=defaultdict(Counter)
    for seed in [7,11,23,47,101]:
        folder=root/f'seed_{seed}';targets=read_document(folder/'split.json')['targets'];counts=Counter()
        for ctx in [c['id'] for c in cat['contexts']]:
            leaf=folder/ctx/'evidence-v2/local'
            policy=read_document(leaf/'policy.json')
            def rule(r):return PolicyRule(r.get('rule_id','audit'),tuple((k,frozenset(v)) for k,v in r['subject_conditions'].items()),
                tuple((k,frozenset(v)) for k,v in r['object_conditions'].items()),frozenset(r['actions']))
            final=set().union(*(semantics.cover(rule(r)) for r in policy['rules']))
            missing={tuple(q[1:]) for t in targets for q in t['delta'] if q[0]==ctx}-final
            observed={tuple(q) for batch in read_document(folder/ctx/'tape.json')[2:] for q in batch}
            valid=set();rejections=Counter()
            rows=read_document(leaf/'candidates.json')
            for r in rows:
                if r['review_decision'] in ['approved','rejected']:
                    review[r['source']][r['review_decision']]+=1
                    review[r['source']]['conditions']+=len(ast.literal_eval(r['subject_conditions']))+len(ast.literal_eval(r['object_conditions']))
                if r['review_decision'].startswith('skipped_'):counts['skipped_positions']+=1
                if r['review_decision']=='rejected':rejections[r['canonical_signature']]+=1
                if r['batch_id']>=2 and r['oracle_valid']:
                    rr=PolicyRule('audit',tuple((k,frozenset(v)) for k,v in ast.literal_eval(r['subject_conditions'])),
                        tuple((k,frozenset(v)) for k,v in ast.literal_eval(r['object_conditions'])),frozenset({r['action']}))
                    valid.update(semantics.cover(rr))
            counts['repeated_rejections']+=sum(max(0,n-1) for n in rejections.values())
            for q in missing:
                counts['correct_unaccepted' if q in valid else 'observed_no_correct_proposal' if q in observed else 'unobserved_no_correct_proposal']+=1
        byseed[seed]=dict(counts);total.update(counts)
    expected={'correct_unaccepted':438,'observed_no_correct_proposal':488,'unobserved_no_correct_proposal':508,
              'skipped_positions':168,'repeated_rejections':103}
    if dict(total)!=expected:raise RuntimeError(f'previous diagnosis did not reproduce: {total}')
    return dict(total=dict(total),by_seed=byseed,conditional_review_by_source={k:dict(v) for k,v in review.items()})


def pooled(rows,folder,profile):
    if folder.name=='development' and profile=='evidence-v3-rg':folder=folder.parent/'development_extension'
    rs=[r for r in rows if r['profile']==profile]
    sums={k:sum(r.get(k,0) for r in rs) for k in ['reviewed','approved','targets','recovered','censored',
        'target_permissions','recovered_permissions','final_wsc','final_rules']}
    survival=[r for x in rs for r in read_document(folder/f"seed_{x['seed']}"/profile/'local/survival.json')]
    km=kaplan_meier(survival,rs[0]['horizon'])
    return dict(**sums,precision=sums['approved']/sums['reviewed'] if sums['reviewed'] else None,
        full_recovery=sums['recovered']/sums['targets'],permission_recovery=sums['recovered_permissions']/sums['target_permissions'],
        rmst=km['rmst'],median=km['median'],km=km)


def detailed_diagnosis(root,seeds,profiles):
    out={}
    for profile in profiles:
        counts=Counter()
        for seed in seeds:
            for ctx in read_document(root/'catalogue.json')['contexts']:
                cohort='development_extension' if profile=='evidence-v3-rg' else 'development'
                leaf=root/cohort/f'seed_{seed}'/ctx['id']/profile/'local'
                rows=read_document(leaf/'permission_trace.json');per={}
                for r in rows:
                    if not r['active']:continue
                    key=tuple(r['permission']);item=per.setdefault(key,dict(ever_valid=False))
                    item['ever_valid'] |= r['valid_proposal']
                    for field in ['gate','triage','graph','generated']:item[field]=item.get(field,False) or r[field]
                    item['covered']=r['covered_after']
                observed={tuple(q) for batch in read_document(leaf.parents[1]/'tape.json')[2:] for q in batch}
                for q,r in per.items():
                    if r['covered']:continue
                    if r['ever_valid']:reason='correct_unaccepted'
                    elif q not in observed:reason='unobserved_no_correct_proposal'
                    elif not r['gate']:reason='observed_not_gate'
                    elif not r['triage']:reason='gate_not_triage'
                    elif not r['graph']:reason='triage_no_graph'
                    elif not r['generated']:reason='graph_no_generated_proposal'
                    else:reason='only_invalid_proposals'
                    counts[reason]+=1
        out[profile]=dict(counts)
    return out


def csv_rows(path,rows):
    keys=sorted(set().union(*(r.keys() for r in rows)))
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=keys);writer.writeheader()
        writer.writerows([{k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in r.items()} for r in rows])


def pct(value):return '—' if value is None else f'{100*value:.2f}%'


def table(stats,profiles):
    lines=['| Cấu hình | Precision | Quyền phục hồi | Target đủ | RMST | Review |',
           '|---|---:|---:|---:|---:|---:|']
    for p in profiles:
        r=stats[p];lines.append(f"| {p} | {pct(r['precision'])} | {pct(r['permission_recovery'])} | {r['recovered']}/{r['targets']} | {r['rmst']:.3f} | {r['reviewed']} |")
    return '\n'.join(lines)


def figures(root,rows,selected,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    profiles=['evidence-v2',*selected];colors=plt.get_cmap('tab10')
    fig,ax=plt.subplots(figsize=(7,5))
    for i,p in enumerate(profiles):
        rs=[r for r in rows if r['profile']==p]
        ax.scatter([r['review_precision']*100 for r in rs],[r['recovery_rate']*100 for r in rs],color=colors(i),alpha=.3)
        ax.scatter(sum(r['review_precision'] for r in rs)/len(rs)*100,sum(r['recovery_rate'] for r in rs)/len(rs)*100,
                   color=colors(i),s=90,marker='X',label=p)
    ax.set(xlabel='Review precision (%)',ylabel='Full target recovery (%)',title='Fresh confirmation seeds; X = seed macro mean')
    ax.grid(alpha=.2);ax.legend(fontsize=8);fig.tight_layout()
    fig.savefig(out/'pareto_confirmation.png',dpi=180);fig.savefig(out/'pareto_confirmation.svg');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for i,p in enumerate(profiles):
        surv=[r for seed in CONFIRM for r in read_document(root/'confirmation'/f'seed_{seed}'/p/'local/survival.json')]
        km=kaplan_meier(surv,5)
        # The implementation's points expose survival after processing event/censor ties.
        points=km['curve'];x=[0]+[a['time'] for a in points]+[5];y=[1]+[a['not_yet_recovered'] for a in points]+[points[-1]['not_yet_recovered'] if points else 1]
        axes[0].step(x,y,where='post',label=p,color=colors(i),linestyle=['-','--',':'][i])
        if points and points[-1]['censored']:
            axes[0].plot(5,points[-1]['not_yet_recovered'],marker='+',color=colors(i),markersize=10)
        curves=[]
        for seed in CONFIRM:
            calls=[0]*8;covered=[0]*8;total=0
            for ctx in read_document(root/'catalogue.json')['contexts']:
                leaf=root/'confirmation'/f'seed_{seed}'/ctx['id']/p/'local'
                batches=read_document(leaf/'batches.json')
                for b in batches:calls[b['batch_id']]+=b['reviewed']
                permissions=defaultdict(set);universe=set()
                for r in read_document(leaf/'permission_trace.json'):
                    if r['active']:
                        universe.add(tuple(r['permission']))
                        if r['covered_after']:permissions[r['batch']].add(tuple(r['permission']))
                total+=len(universe)
                for b,qs in permissions.items():covered[b]+=len(qs)
            cumulative=0;curve=[(0,0)]
            for b in range(8):cumulative+=calls[b];curve.append((cumulative,covered[b]/total))
            curves.append(curve)
        budgets=list(range(0,401,10))
        means=[sum(max([y for x,y in curve if x<=budget],default=0) for curve in curves)/len(curves) for budget in budgets]
        axes[1].step(budgets,[v*100 for v in means],where='post',label=p,color=colors(i),linestyle=['-','--',':'][i])
    axes[0].set(xlabel='Batches since activation',ylabel='Not yet fully recovered',ylim=(0,1.02),title='Kaplan–Meier; right censoring at 5')
    axes[1].set(xlabel='Cumulative actual reviews (all contexts)',ylabel='Missing permissions recovered (%)',title='Recovery under review-call caps')
    for ax in axes:ax.grid(alpha=.2);ax.legend(fontsize=7)
    fig.tight_layout();fig.savefig(out/'survival_review_budget.png',dpi=180);fig.savefig(out/'survival_review_budget.svg');plt.close(fig)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,default=ROOT/'outputs/json_balanced_20261024')
    parser.add_argument('--allow-incomplete-sensitivity',action='store_true')
    args=parser.parse_args()
    root=args.root;out=root/'reports';out.mkdir(exist_ok=True)
    dev=read_document(root/'development/results.json')+read_document(root/'development_extension/results.json');confirm=read_document(root/'confirmation/results.json');selection=read_document(root/'selection.json')
    if {r['seed'] for r in confirm}!=set(CONFIRM):raise RuntimeError('incomplete confirmation seeds')
    selected=selection['selected'];profiles=['p0','baseline','evidence-v2',*selected]
    sensitivity={}
    pending_sensitivity=[]
    for name in ['sensitivity_batches','sensitivity_requests']:
        if not (root/name/'results.json').exists() and args.allow_incomplete_sensitivity:
            pending_sensitivity.append(name);continue
        sr=read_document(root/name/'results.json')
        sensitivity[name]={p:pooled(sr,root/name,p) for p in profiles}
    stats={p:pooled(confirm,root/'confirmation',p) for p in profiles};dm=macro(dev);cm=macro(confirm)
    diagnosis=previous_diagnosis();write_json(out/'previous_diagnosis.json',diagnosis)
    funnel=detailed_diagnosis(root,DEV,['evidence-v2',*selected]);write_json(out/'development_funnel.json',funnel)
    diffs=[]
    for p in selected:
        for seed in CONFIRM:
            a=next(r for r in confirm if r['seed']==seed and r['profile']=='evidence-v2');b=next(r for r in confirm if r['seed']==seed and r['profile']==p)
            diffs.append(dict(seed=seed,profile=p,**{k:b[k]-a[k] for k in ['review_precision','recovery_rate','permission_recovery_rate','rmst','reviewed','final_wsc']}))
    promotion={p:all(cm[p][k]>=cm['evidence-v2'][k] for k in ['review_precision','recovery_rate','permission_recovery_rate']) and
                  any(cm[p][k]>cm['evidence-v2'][k] for k in ['review_precision','recovery_rate']) for p in selected}
    write_json(out/'comparison.json',dict(development_macro=dm,confirmation_macro=cm,pooled=stats,selection=selection,
        promotion_eligible=promotion,paired_differences=diffs,sensitivity=sensitivity,pending_sensitivity=pending_sensitivity))
    csv_rows(out/'development_ablation.csv',dev);csv_rows(out/'confirmation.csv',confirm);csv_rows(out/'paired_differences.csv',diffs)
    source_reviews={}
    for p in selected:
        counts=defaultdict(Counter)
        for seed in CONFIRM:
            for ctx in read_document(root/'catalogue.json')['contexts']:
                for r in read_document(root/'confirmation'/f'seed_{seed}'/ctx['id']/p/'local/candidates.json'):
                    counts[r['source']][r['review_decision']]+=1
        source_reviews[p]={k:dict(v) for k,v in counts.items()}
    write_json(out/'candidate_source_review.json',source_reviews)
    source_table=['| Cấu hình | Nguồn | Duyệt | Review thực tế | Precision có điều kiện |',
                  '|---|---|---:|---:|---:|']
    for p,sources in source_reviews.items():
        for source,counts in sorted(sources.items()):
            approved=counts.get('approved',0);reviewed=approved+counts.get('rejected',0)
            source_table.append(f"| {p} | {source} | {approved} | {reviewed} | {pct(approved/reviewed if reviewed else None)} |")
    relation_note=('Trong mười seed xác nhận, chưa có ứng viên từ nguồn relational được duyệt. Có hỗ trợ và kiểm thử nhánh quan hệ không đồng nghĩa đã chứng minh khai phá quan hệ thành công trên catalogue này.'
                   if not any(s.get('relational',{}).get('approved',0) for s in source_reviews.values()) else '')
    figures(root,confirm,selected,out)
    devstats={p:pooled(dev,root/'development',p) for p in sorted({r['profile'] for r in dev})}
    counts=diagnosis['total']
    text=f'''# Chẩn đoán điểm nghẽn JSON

Đếm lại toàn bộ ledger evidence-v2 của các seed 7, 11, 23, 47, 101 tái lập đúng 1.434 quyền còn thiếu:

| Nhóm không trùng nhau | Quyền |
|---|---:|
| Từng có ứng viên đúng nhưng chưa được chấp nhận | {counts['correct_unaccepted']} |
| Đã được yêu cầu sau kích hoạt, chưa có ứng viên đúng | {counts['observed_no_correct_proposal']} |
| Chưa được yêu cầu sau kích hoạt và chưa có ứng viên đúng | {counts['unobserved_no_correct_proposal']} |

Có {counts['skipped_positions']} vị trí shortlist bị skip và {counts['repeated_rejections']} lượt từ chối lặp cùng biểu thức trong cùng ngữ cảnh. Đây không phải các rule khác nhau.

Graph giữ cả thuộc tính chung không cần thiết. Ba ứng viên đúng tại batch 3, seed 11, ngữ cảnh approved có 41 điều kiện; phép kiểm toàn catalogue cho phép rút còn hai mà tập quyền không đổi. Công thức điểm benefit/(1+WSC) vì vậy tạo bất lợi cho biểu thức dài. Rule 36 từng có đề xuất đúng ở hạng 15–22; việc chưa phục hồi không thể chỉ quy cho thiếu dữ liệu.

Nhánh giả thuyết ngắn trước đây chỉ dùng role/department và type, tối đa hai điều kiện, không có quan hệ. Bản mới giữ nhánh này và bổ sung có giới hạn các quan hệ công khai, tinh chỉnh từ phản ví dụ được reviewer xác nhận. Không dùng target để tạo điều kiện.

Funnel phát triển sau cải tiến, gán nguyên nhân theo giai đoạn quan sát được:

```json
{json.dumps(funnel,ensure_ascii=False,indent=2)}
```

Một quyền chưa từng được yêu cầu vẫn có thể được suy rộng đúng. Các nhãn oracle trong candidate_stages và target_id trong permission_trace chỉ phục vụ đánh giá sau quyết định. Truy vết giữ nguyên ID và batch của record gốc; gate/triage có thể phát lại bằng chứng lịch sử, không tăng số request raw.

Dữ liệu đếm lại: [previous_diagnosis.json](previous_diagnosis.json), [development_funnel.json](development_funnel.json). Ledger trước/sau từng bộ lọc, record và quyền nằm trong các thư mục development/seed_*/context/profile/local.
'''
    (out/'CHAN_DOAN_DIEM_NGHEN.md').write_text(text)
    regressions='\n'.join(f"| {d['seed']} | {d['profile']} | {100*d['review_precision']:+.2f} | {100*d['recovery_rate']:+.2f} | {100*d['permission_recovery_rate']:+.2f} | {d['rmst']:+.3f} |" for d in diffs)
    sensitivity_text='\n\n'.join(f"### {name}: H={'13' if name=='sensitivity_batches' else '5'}\n\n"+table(ss,profiles) for name,ss in sensitivity.items())
    if pending_sensitivity:sensitivity_text+='\n\nĐang chạy, chưa có tổng hợp hoàn chỉnh: '+', '.join(pending_sensitivity)+'. Bảng xác nhận chính phía trên đã đủ mười seed.'
    timing_table=['| Cấu hình | Pipeline tổng (s) | Chuẩn bị ứng viên + audit (s) | Graph global kiểm chứng (s) | Oracle gán nhãn đánh giá (s) | Kiểm chứng export (s) |',
                  '|---|---:|---:|---:|---:|---:|']
    for p in profiles:
        rs=[r for r in confirm if r['profile']==p]
        timing_table.append(f"| {p} | {sum(r.get('seconds',0) for r in rs):.2f} | {sum(r['phase_seconds'].get('candidate_preparation_and_audit',0) for r in rs):.2f} | {sum(r['phase_seconds'].get('global_graph_verification',0) for r in rs):.2f} | {sum(r['phase_seconds'].get('oracle_labels_for_evaluation',0) for r in rs):.2f} | {sum(r.get('export_verification_seconds',0) for r in rs):.2f} |")
    function_timing=''
    timing_path=root/'timing_profile/results.json'
    if timing_path.exists():
        ft=read_document(timing_path)
        function_timing='| Cấu hình | Gate (s) | Triage (s) | Ứng viên local (s) | Ứng viên global kiểm chứng (s) | Rút gọn policy (s) |\n|---|---:|---:|---:|---:|---:|\n'
        for r in ft['rows']:
            function_timing+='| '+r['profile']+' | '+' | '.join(f"{r['seconds'].get(k,0):.3f}" for k in ['gate','triage','candidate_local','candidate_global_verification','compaction'])+' |\n'
        function_timing+='\nĐo bổ sung trực tiếp từng hàm trên seed 42, bốn ngữ cảnh, cùng ngân sách chính; kiểm tra policy và số review từng batch khớp lượt phát triển gốc. Thời gian rút gọn là thời gian hàm compaction thực tế. Hàm sinh ứng viên local chạy trước và làm ấm cache cho lượt global; hai cột đó không phải benchmark hiệu năng độc lập. Lượt đo chịu tải từ các khảo sát đang chạy, không dùng kết luận speedup. Dữ liệu: timing_profile/results.json và experiments/time_json_balanced.py.'
    elif not args.allow_incomplete_sensitivity:
        raise RuntimeError('missing separate function-level timing')
    outcome='\n\n'.join(f"{p}: precision {100*(stats[p]['precision']-stats['evidence-v2']['precision']):+.2f} điểm %, target đủ {100*(stats[p]['full_recovery']-stats['evidence-v2']['full_recovery']):+.2f} điểm %, quyền phục hồi {100*(stats[p]['permission_recovery']-stats['evidence-v2']['permission_recovery']):+.2f} điểm % so với evidence-v2 trên mười seed mới." for p in selected)
    default_note=('Có cấu hình đạt điều kiện không suy giảm trên các macro chỉ số chính; giữ tên profile cụ thể để tái lập.' if any(promotion.values()) else
                  'Không cấu hình mới nào đạt điều kiện không suy giảm đồng thời trên các chỉ số đã chốt. Giữ mặc định và evidence-v2 để đối chiếu; các cấu hình mới là những phương án đánh đổi ưu tiên recovery. Không tuyên bố đã tăng đồng thời precision và recovery.')
    body=f'''# Cải thiện và ablation JSON

Các cấu hình được phát triển trên seed {DEV}; các seed này đã được xem trước và không còn là xác nhận độc lập. Cấu hình được khóa trong selection.json trước mười seed mới {CONFIRM}. Không chọn lại bằng kết quả xác nhận.

Tổ hợp R+G không dùng hàng đợi được bổ sung trong development_extension sau khi thấy đánh đổi của Q trên tập phát triển, trước khi khóa cấu hình và trước xác nhận. Mã chính xác của vòng phát triển đầu được lưu ở development_evaluated_source; vòng bổ sung và xác nhận dùng evaluated_source. Thay đổi trong thuật toán khai phá giữa hai bản chỉ là đăng ký thêm tên/cấu hình R+G; các cấu hình đã chạy không đổi.

R = rút điều kiện giữ nguyên tập quyền trên toàn catalogue, rồi gộp các tập quyền bổ sung tương đương. Q1/Q3/Q5 = giữ ứng viên chưa review, dành một vị trí cho ứng viên chờ lâu nhất và phân bổ 1/3/5 vị trí cho giả thuyết ngắn. G = tối đa một quan hệ, tinh chỉnh thêm một điều kiện từ phản ví dụ, tổng tối đa ba điều kiện tĩnh và 100 giả thuyết bổ sung/ngữ cảnh/batch. Refill thử riêng cách bù skip, vẫn tối đa 10 lần gọi reviewer mỗi batch. TTL phản ví dụ vẫn bằng hai.

## Phát triển và ablation

{table(devstats,list(devstats))}

Chọn bằng macro trung bình seed của precision và tỷ lệ target đủ; lọc mức phục hồi quyền không dưới evidence-v2. Giữ đường Pareto, lấy đại diện precision, recovery và khoảng cách trọng số bằng nhau tới (1,1); trùng đại diện thì chỉ giữ một. Đại diện đã khóa: {selection['representatives']}.

## Xác nhận mới

{table(stats,profiles)}

{outcome}

{default_note}

![Các điểm đánh đổi trên xác nhận](pareto_confirmation.png)

Các tỷ lệ ở bảng trên là gộp tử số/mẫu số. Macro dùng chọn cấu hình và xét điều kiện không suy giảm được lưu riêng trong comparison.json. Điều kiện đủ để cân nhắc thay mặc định: {promotion}. Các chế độ mặc định cũ vẫn có thể tái lập bằng tên profile cụ thể.

Chênh lệch từng seed so với evidence-v2, đơn vị điểm phần trăm; RMST thấp hơn tốt hơn:

| Seed | Cấu hình | Δ precision | Δ target đủ | Δ quyền | Δ RMST |
|---|---|---:|---:|---:|---:|
{regressions}

Không loại seed giảm khỏi báo cáo. Đây là xác nhận theo cách chia và tape trên cùng catalogue mô phỏng, không phải mười miền nghiệp vụ độc lập; không tuyên bố ý nghĩa thống kê từ số target gộp.

Rule count và WSC tính trên cùng biểu diễn adapter hữu hạn, cộng qua các ngữ cảnh/lượt chạy; không đồng nhất với số câu JSON hoặc số rule nghiệp vụ. Target recovery vẫn tính theo nhóm nguồn, không tính từng ACL do adapter sinh ra thành target riêng.

{chr(10).join(source_table)}

Các tỷ lệ theo nguồn có điều kiện trên hàng đợi được chọn; chúng không phải đối chứng nhân quả giữa nguồn ứng viên. {relation_note}

## Ngân sách và thời gian

Thí nghiệm chính cố định bốn ngữ cảnh, tám batch, 120 request/ngữ cảnh/batch, kích hoạt batch 2 và trần review 10. Tape và P0/target dùng chung giữa phương pháp trong từng seed. P0 giữ nguyên không thực hiện review.

![Survival và ngân sách review](survival_review_budget.png)

Đồ thị ngân sách tính recovery đạt được với không quá số lượt gọi reviewer trên trục ngang; đường dừng tăng sau lượt cuối nếu còn ngân sách. Số batch vẫn có ảnh hưởng nên đây là phân tích ngân sách quan sát được, không thay thế thí nghiệm chính.

phase_timings tách sinh request, gate/usage, pattern mining, triage/graph, graph cục bộ, tính graph toàn bộ để kiểm chứng, sinh ứng viên cả hai chế độ, chuẩn bị ứng viên/audit, xếp hạng, nhãn oracle để đánh giá, review, cập nhật/rút gọn và truy vết. JSON-reference và round-trip export có thời gian riêng. Tiền xử lý và sinh tape nằm trong protocol/generation.json. Các lượt chạy dùng nhiều tiến trình được ghi jobs trong protocol; thời gian chỉ mô tả thực thi, không dùng để tuyên bố speedup. Local vẫn chạy đối chứng graph global bên trong.

{chr(10).join(timing_table)}

{function_timing}

Khảo sát 16 batch và 240 request nằm trong sensitivity_*; mọi đối chứng được chạy tương ứng. Không gộp các khảo sát này vào kết quả cùng ngân sách.

{sensitivity_text}

Mã, đầu vào, hash và cấu hình khóa: [selection.json](../selection.json), evaluated_source, protocol từng giai đoạn. Số liệu: [development_ablation.csv](development_ablation.csv), [confirmation.csv](confirmation.csv), [paired_differences.csv](paired_differences.csv).
'''
    (out/'SO_SANH_CAI_TIEN_ABLATION.md').write_text(body)
    survival_table=['| Cấu hình | Target | Sự kiện | Kiểm duyệt phải | H | RMST | Median |',
                    '|---|---:|---:|---:|---:|---:|---:|']
    for p,r in stats.items():
        median='chưa đạt' if r['median'] is None else str(r['median'])
        survival_table.append(f"| {p} | {r['targets']} | {r['recovered']} | {r['censored']} | 5 | {r['rmst']:.3f} | {median} |")
    example_rows=read_document(root/'confirmation'/f'seed_{CONFIRM[0]}'/selected[0]/'local/survival.json')
    examples=[next((r for r in example_rows if r['event'] is status),None) for status in [True,False]]
    survival=f'''# Review precision và recovery/survival

Review precision = số ứng viên được duyệt / số ứng viên thực sự được review. Deny công khai, phản ví dụ còn hiệu lực và skip không được tính thành lượt review thành công. Báo đồng thời số lượt gọi để tránh diễn giải việc chỉ review ít là cải thiện toàn pipeline.

{table(stats,profiles)}

{chr(10).join(survival_table)}

Reviewer là oracle mô phỏng so với policy tham chiếu đã diễn giải và đóng băng; precision không phải chứng nhận độc lập tính đúng nghiệp vụ của bản trích xuất JSON.

Recovery đủ là khôi phục toàn bộ delta quyền của một nhóm rule nguồn trên mọi ngữ cảnh liên quan. Không yêu cầu khôi phục đúng câu chữ. Quyền tính theo tập hợp khử trùng; target tính theo nhóm nguồn. Cùng rule xuất hiện trong nhiều seed tạo nhiều lần xuất hiện thí nghiệm, không tạo các rule nghiệp vụ độc lập.

Với target i, thời gian bắt đầu là batch kích hoạt a_i=2; sự kiện xảy ra ở batch đầu tiên r_i mà toàn bộ delta được bao phủ. Lưu duration=min(r_i,7)-2 và event=1 nếu phục hồi trong kỳ; ngược lại duration=5 và event=0. Target chưa phục hồi ở batch cuối là quan sát kiểm duyệt phải, không bị bỏ khỏi mẫu và không được gán là đã phục hồi tại batch 7. Đây là áp dụng ngữ nghĩa [kiểm duyệt phải của NIST](https://www.itl.nist.gov/div898/handbook/apr/section1/apr131.htm) cho thời gian phục hồi.

S(t) là xác suất chưa phục hồi đủ sau t batch. Ước lượng Kaplan–Meier dùng số sự kiện và số target còn trong risk set, xử lý sự kiện trước kiểm duyệt khi cùng thời điểm; xem [NIST Kaplan–Meier](https://www.itl.nist.gov/div898/handbook/apr/section2/apr215.htm). RMST(H)=tích phân S(t) từ 0 tới H; thí nghiệm chính dùng H=5. RMST thấp hơn biểu thị thời gian chờ hạn chế ngắn hơn. Một sự kiện mới ở đúng H tăng tỷ lệ phục hồi cuối kỳ nhưng không giảm phần diện tích trước H. Không lấy trung bình riêng các target đã phục hồi để thay thế RMST.

Nếu S(t) không xuống 0,5 trong kỳ thì median không xác định. Không ngoại suy ra ngoài thời hạn đã quan sát. Khảo sát 16 batch có H=13 và phải báo riêng với H=5.

Trường recovery_latency_batches trong batch metrics lịch sử có thể chỉ mô tả những target đã phục hồi. Báo cáo này không dùng trường đó thay cho survival hoặc RMST có kiểm duyệt.

Ví dụ dòng sự kiện và kiểm duyệt của seed {CONFIRM[0]}, cấu hình {selected[0]}:

```json
{json.dumps([r for r in examples if r is not None],ensure_ascii=False,indent=2)}
```

Phân bổ review theo nguồn ứng viên và trạng thái: [candidate_source_review.json](candidate_source_review.json). Các tỷ lệ từ nguồn này là có điều kiện trên hàng đợi được chọn, không chứng minh một nguồn tốt hơn trên toàn không gian giả thuyết.

![Kaplan–Meier và ngân sách](survival_review_budget.png)

Dữ liệu sự kiện gốc: confirmation/seed_*/profile/local/survival.json; mỗi dòng giữ target_id, source_ids, activation_batch, first_recovery_batch, duration, event và kích thước delta. Tổng hợp đầy đủ và đường KM: [comparison.json](comparison.json). Không suy rộng các kết quả mô phỏng này thành log truy cập thực tế hoặc tính đúng trên thực thể ngoài catalogue.

## Đoạn tiếng Anh dùng cho bản thảo

Review precision is the fraction of actually reviewed proposals that are approved against the frozen simulation reference policy. Proposals filtered by known Deny constraints or active reviewer counterexamples, and proposals skipped without a new review, are excluded from the denominator. We report the number of actual reviews alongside precision. This measure assesses proposal correctness within the simulated catalogue, rather than the independent business validity of the extracted policy.

Recovery is evaluated using survival analysis, treating source-rule groups not yet fully recovered in the final batch as right-censored observations. An event occurs when the deployed policy covers every initially missing permission of a group across all relevant contexts. Time is measured in batches since activation. We report Kaplan–Meier estimates and restricted mean time to recovery over the common five-batch horizon, including censored groups; partial permission recovery is reported separately.

On the ten prespecified confirmation seeds, evidence-v3-g recovered {stats['evidence-v3-g']['recovered']}/{stats['evidence-v3-g']['targets']} source-group instances, compared with {stats['evidence-v2']['recovered']}/{stats['evidence-v2']['targets']} for evidence-v2, while pooled review precision decreased from {100*stats['evidence-v2']['precision']:.2f}% to {100*stats['evidence-v3-g']['precision']:.2f}%. The results therefore describe a recovery–precision trade-off, rather than a simultaneous improvement in both outcomes.
'''
    (out/'REVIEW_PRECISION_RECOVERY_SURVIVAL.md').write_text(survival)
    print(json.dumps(dict(selected=selected,pooled={p:{k:v for k,v in r.items() if k!='km'} for p,r in stats.items()},promotion_eligible=promotion),indent=2))


if __name__=='__main__':main()
