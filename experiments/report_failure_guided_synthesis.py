"""Build the human report and scientific figure from completed locked results."""
from pathlib import Path
from collections import Counter, defaultdict
import json
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.research.generalization_protocol import stats
OUT=ROOT/'outputs/research/typed_rule_synthesis_2026-10-09_v2'


def main():
    summary=json.loads((OUT/'summary.json').read_text());models=json.loads((OUT/'models.lock.json').read_text())
    queries=json.loads((OUT/'query_audit.json').read_text());gate=json.loads((OUT/'quality_gate.json').read_text())
    bias=json.loads((OUT/'bias_capacity_diagnostics.json').read_text());integrity=json.loads((OUT/'final_integrity_audit.json').read_text())
    complete=json.loads((OUT/'complete.json').read_text());manifest=json.loads((OUT/'holdout_manifest.lock.json').read_text())
    protocol=json.loads((OUT/'protocol.lock.json').read_text());results=json.loads((OUT/'results.json').read_text())
    index={(r['family'],r['scenario'],r['method'],r['strategy'],r['budget'],r['population']):r for r in summary if r['scope']=='universe'}
    def pm(s,scale=100):
        if s['mean'] is None:return '—'
        return f"{s['mean']*scale:.2f} ± {s['sd']*scale:.2f}" if s['sd'] is not None else f"{s['mean']*scale:.2f}"
    def table(rows,headers):return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |',*['| '+' | '.join(map(str,row))+' |' for row in rows]])
    report=['# Kết quả baseline tổng hợp luật quan hệ từ phản ví dụ',
        '',f"Đã hoàn tất **{complete['models']} model, {complete['fresh_populations']} population mới, {complete['rows']} hàng đánh giá**. Bộ học TRS-FG là triển khai riêng của dự án: typed rule synthesis từ observed DENY phản ví dụ, MILP cover và query bất đồng. Không phải Popper/ILASP, không chỉ là một cấu hình CART/beam.",
        '',f"**{sum(x['quality_gate'] for x in gate)}/{len(gate)} ô method/scenario/query đạt gate chất lượng P≥.90 và R≥.90 ở mọi seed trên mọi population mới**; thêm điều kiện hoàn tất coverage train thì {sum(x['eligible'] for x in gate)}/{len(gate)} đủ điều kiện. Các cải thiện riêng lẻ không đủ để công bố baseline đã giải quyết generalization ReBAC.",
        '', 'Ở slice đã định trước standard/random_05/disagreement200, e-doc TRS tăng recall từ69.31% của CART lên78.15%, nhưng precision giảm từ98.00% xuống68.99%. Trên eWorkforce, TRS đạt P89.99%/R81.69%, còn CART đạt87.91%/79.32%. Đây là trade-off giữa khôi phục quyền và cấp nhầm, không phải cải thiện đồng thời cả hai.',
        '', '## Thiết kế và kiểm chứng',
        '', 'Hai họ eWorkforce/e-doc, hai scenario random_05/hidden_permit, năm seed; budget0 và200; hai strategy random/disagreement. Mỗi strategy dùng bốn batch50. A/B và hai control A_IDfree/B_IDfree nhận cùng observations với TRS. Control IDfree có đúng atom dictionary của TRS; A/B đầy đủ giữ hằng ID như bản trước. Test gồm standard, sparse/low, dense/high mới của mỗi họ, chỉ sinh sau khi model/query transcripts đã khóa. Không dùng test cũ như một holdout độc lập và không chọn lại theo test.',
        '',f"{integrity['matched_groups']} nhóm input đều khớp; các cặp A/B có dictionary/matrix hash khớp. {complete['total_queries']} lượt hỏi trong {complete['query_timelines']} timeline, mỗi timeline đúng200 request khác nhau trong reserved pool. {complete['forbidden_reads']} lần đọc bị cấm. {complete['native_distinct']} transferred policies khác cấu trúc trên đích đều khớp Python/native Java; mỗi reference population cũng được native kiểm tra. Ledger FP/FN theo partition đối chiếu được với toàn bộ universe. 30 kiểm thử motif/regression đã qua, gồm trường hợp cần4 Boolean guards và native roundtrip.",
        '', '## Chất lượng trên population standard mới',
        '', 'Số liệu dưới đây là mean ± sample SD qua **5 seed log trên cùng population**. P/R viết theo phần trăm. Tất cả method dùng transcript disagreement200 của TRS; budget zero và random200 được lưu đầy đủ trong CSV/summary. WSC là trên graph đích, gồm exact-type guard khi cần.']
    tables={}
    for family in protocol['families']:
        pop=next(e['id'] for e in manifest if e['family']==family and e['shift']=='standard')
        for scenario in protocol['scenarios']:
            rows=[]
            for method in ['TRS','A','B','A_IDfree','B_IDfree']:
                r=index[(family,scenario,method,'disagreement',200,pop)]
                model_rows=[m for m in models if m['family']==family and m['scenario']==scenario and m['method']==method and m['strategy']=='disagreement' and m['budget']==200]
                rows.append([method,pm(r['precision']),pm(r['recall']),pm(r['wsc'],1),f"{sum(m['learner_status']=='completed' for m in model_rows)}/5"])
            report+=['',f'### {family} / {scenario}','',table(rows,['Method','P (%)','R (%)','WSC','Train hoàn tất'])]
            tables[(family,scenario)]=rows
    report+=['','## Chuyển sang các distribution khác','','TRS với disagreement200; mỗi ô là P / R, mean±SD (%). Không gộp populations để tính một SD chung.']
    rows=[]
    for family in protocol['families']:
        for scenario in protocol['scenarios']:
            values=[]
            for shift in ['standard','sparse_low','dense_high']:
                pop=next(e['id'] for e in manifest if e['family']==family and e['shift']==shift)
                r=index[(family,scenario,'TRS','disagreement',200,pop)];values.append(pm(r['precision'])+' / '+pm(r['recall']))
            rows.append([family,scenario,*values])
    report+=['',table(rows,['Family','Log','Standard','Sparse/low','Dense/high'])]
    report+=['','## Query có giúp khai phá thêm quyền không?','','Bảng này đếm **PERMIT nhận được trong200 query**, mean±SD riêng qua5 seed của mỗi scenario. Số nhãn PERMIT nhiều hơn không tự nó chứng minh policy transfer tốt hơn.']
    rows=[]
    query_summary=[]
    for family in protocol['families']:
        for scenario in protocol['scenarios']:
            parts={strategy:[q for q in queries if q['family']==family and q['scenario']==scenario and q['strategy']==strategy] for strategy in protocol['strategies']}
            counts={s:stats([q['permits'] for q in records]) for s,records in parts.items()}
            rows.append([family,scenario,pm(counts['random'],1),pm(counts['disagreement'],1)])
            query_summary.append(dict(family=family,scenario=scenario,**counts))
    report+=['',table(rows,['Family','Log','Random200: PERMIT','Disagreement200: PERMIT'])]
    rows=[]
    for family in protocol['families']:
        for scenario in protocol['scenarios']:
            pop=next(e['id'] for e in manifest if e['family']==family and e['shift']=='standard')
            values=[]
            for strategy,budget in [('none',0),('random',200),('disagreement',200)]:
                r=index[(family,scenario,'TRS',strategy,budget,pop)]
                values.append(pm(r['precision'])+' / '+pm(r['recall']))
            rows.append([family,scenario,*values])
    report+=['','Ảnh hưởng query lên TRS ở standard population mới:','',''+table(rows,['Family','Log','Budget0 P/R','Random200 P/R','Disagreement200 P/R'])]
    report+=['','## Giới hạn biểu đạt và tài nguyên','','Đợt v1 được giữ nguyên là train-only development, không sinh/mở fresh test. Pilot e-doc v1 bỏ sót227/704 positive; kiểm tra không giới hạn candidate cho body≤3 vẫn buộc bỏ sót220, nên tăng thời gian solver không giải quyết giới hạn này. Motif4 Boolean guards xác nhận cần bước sinh separator. V2 dùng body≤6, chọn DENY witness gần positive, chia ngân sách theo positive signature; pilot train v2 còn114 FN và không FP. Các con số pilot không phải holdout performance.']
    rows=[]
    for family in protocol['families']:
        for scenario in protocol['scenarios']:
            b=[d for d in bias if d['family']==family and d['scenario']==scenario and d['strategy']=='disagreement' and d['budget']==200]
            m=[m for m in models if m['family']==family and m['scenario']==scenario and m['method']=='TRS' and m['strategy']=='disagreement' and m['budget']==200]
            rows.append([family,scenario,pm(stats([d['observed_permits'] for d in b]),1),pm(stats([d['actual_fn'] for d in b]),1),pm(stats([d['any_boolean_formula_unavoidable_fn'] for d in b]),1),pm(stats([x['fit_seconds'] for x in m]),1)])
    report+=['','Các FN trong **train** của TRS disagreement200; collision floor là số positive có cùng toàn bộ feature signature với một observed DENY. Bất kỳ Boolean formula nào trên atom dictionary hiện tại cũng không thể vừa phủ positive đó vừa tôn trọng DENY. Đây là lower bound trên log, không phải lower bound recall trên đồ thị mới. Phần FN vượt floor chưa được quy riêng cho độ sâu, search cap, alias cap hoặc solver.','',table(rows,['Family','Log','Observed PERMIT','Actual FN','Collision floor FN','Final fit (s)'])]
    report+=['','Không có hằng object ID là bias có chủ đích, nhưng target generator dùng ID phòng ban, office, position, type và tenant cụ thể. Một số target fragments thiếu tín hiệu semantic ổn định trong public schema. Có thể phân biệt request trong train bằng conjunction dài hơn mà vẫn không nhận dạng đúng vai trò trên graph mới; grammar collision chỉ chứng minh một phần của giới hạn. Không quy mọi FN cho việc loại ID.',
        '', 'Portfolio tối đa6 chính sách, không đầy đủ; khi train coverage thiếu, chúng là partial hypotheses. Vote uncertainty không đại diện mọi chính sách khả dĩ. Screen8192 chỉ kiểm tra một mẫu pool; zero disagreement trong screen không chứng minh toàn pool không phân biệt được. Type/action partition chưa có positive bị default DENY ở mọi hypothesis, nên shared omissions dựa vào exploration để được phát hiện. Không có equivalence oracle hoặc counterfactual graph queries.',
        '', 'Solver tối ưu trên candidate hữu hạn của từng partition khi receipt báo optimal; không bảo đảm đầy đủ grammar hoặc tối ưu WSC của policy sau gộp action. Nhiều checkpoint giới hạn tìm kiếm/alias phải được đọc cùng quality. Timing model tái dùng và concurrency/cache khác nhau; không dùng bảng fit để kết luận speedup.',
        '', '## Kết luận và bước nghiên cứu phù hợp',
        '', 'Baseline đã kiểm chứng được pipeline tổng hợp luật quan hệ và query phân biệt cấu trúc, với các đối chứng cùng nhãn/cùng bias. Kết quả cần đánh giá đồng thời recall, false permits và độ ổn định trên từng population; chưa có cơ sở coi typed ILP/MILP tự động vượt CART/beam hoặc coi thêm query là đủ.',
        '', 'Hướng tiếp theo có căn cứ là bổ sung/kiểm chứng semantic categorical anchors cho các đối tượng hiện được reference chọn bằng ID, và kiểm tra coverage của path grammar trước khi nâng learner. Một benchmark với luật thuần cấu trúc, cùng một chính sách portable qua graphs, sẽ giúp tách năng lực học quan hệ khỏi bài toán nhận dạng các vai trò không được biểu diễn. Với query, cần kiểm tra cả các vùng unanimous PERMIT để tìm sai cấp quyền, lẫn shared omissions ở typed partitions ít bằng chứng; không chỉ vote disagreement của portfolio hiện có. Đây là đề xuất nghiên cứu tiếp, chưa phải kết quả đã thực hiện.',
        '', '## Artifacts',
        '', '[Protocol cuối](FAILURE_GUIDED_SYNTHESIS_PROTOCOL_2026-10-09.md); [CSV từng seed/population/scope](../outputs/research/typed_rule_synthesis_2026-10-09_v2/results.csv); [Summary mean/SD](../outputs/research/typed_rule_synthesis_2026-10-09_v2/summary.json); [Gate](../outputs/research/typed_rule_synthesis_2026-10-09_v2/quality_gate.json); [Bias diagnosis](../outputs/research/typed_rule_synthesis_2026-10-09_v2/bias_capacity_diagnostics.json); [Matched inputs](../outputs/research/typed_rule_synthesis_2026-10-09_v2/matched_input_audit.json); [Integrity audit](../outputs/research/typed_rule_synthesis_2026-10-09_v2/final_integrity_audit.json).',
        '', '![P/R trên fresh populations, mean±SD qua5 seed](../outputs/research/typed_rule_synthesis_2026-10-09_v2/transfer_quality.png)',
        '', 'Nguồn phương pháp: [Learning programs by learning from failures](https://link.springer.com/article/10.1007/s10994-020-05934-z), [SciPy MILP/HiGHS](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.milp.html), [active black-box ReBAC, Iyer & Masoumzadeh](https://researchconnect.suny.edu/en/publications/learning-relationship-based-access-control-policies-from-black-bo/). Baseline không tái hiện nguyên thuật toán hay bảo đảm oracle của các công trình đó.']
    target=ROOT/'docs/FAILURE_GUIDED_SYNTHESIS_RESULTS_2026-10-09.md';body='\n'.join(report)+'\n'
    body=body.replace('../outputs/research/',str(ROOT/'outputs/research')+'/')
    body=body.replace('(FAILURE_GUIDED_SYNTHESIS_PROTOCOL_2026-10-09.md)','('+str(ROOT/'docs/FAILURE_GUIDED_SYNTHESIS_PROTOCOL_2026-10-09.md')+')')
    target.write_text(body);(OUT/'report.md').write_text(body)
    (OUT/'headline_summary.json').write_text(json.dumps(dict(complete=complete,gate_passed=sum(x['quality_gate'] for x in gate),gate_cells=len(gate),query_permits=query_summary),indent=2)+'\n')
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    figure,axes=plt.subplots(4,2,figsize=(12,12),sharex=True,sharey=True)
    styles={'TRS':('#00876c','o','TRS-FG'),'A':('#d9544d','s','CART A'),'B':('#4774ad','^','Beam B')}
    for row,(family,scenario) in enumerate((f,s) for f in protocol['families'] for s in protocol['scenarios']):
        for col,metric in enumerate(['precision','recall']):
            ax=axes[row,col]
            for method,(color,marker,label) in styles.items():
                cells=[index[(family,scenario,method,'disagreement',200,next(e['id'] for e in manifest if e['family']==family and e['shift']==shift))][metric] for shift in ['standard','sparse_low','dense_high']]
                y=[c['mean'] if c['mean'] is not None else np.nan for c in cells];err=[c['sd'] if c['sd'] is not None else 0 for c in cells]
                ax.errorbar(range(3),y,yerr=err,color=color,marker=marker,capsize=3,label=label)
            ax.axhline(.9,linestyle='--',color='#777',linewidth=.8)
            ax.set_ylim(-.03,1.04);ax.set_xlim(-.15,2.15);ax.grid(alpha=.2);ax.set_title(f'{family} / {scenario} — {metric}')
            ax.set_xticks(range(3),['standard','sparse / low','dense / high']);ax.tick_params(labelbottom=True)
    handles,labels=axes[0,0].get_legend_handles_labels();figure.legend(handles,labels,loc='lower center',ncol=3)
    figure.suptitle('Fresh population transfer: shared disagreement query log, budget 200\nMean ± sample SD across 5 log seeds; dashed line = 0.90',fontsize=13)
    figure.tight_layout(rect=(0,.03,1,.95));figure.savefig(OUT/'transfer_quality.png',dpi=160);figure.savefig(OUT/'transfer_quality.pdf');plt.close(figure)
    print(target)

if __name__=='__main__':main()
