"""Paired seed-level comparison, retaining every planned cell and any failure."""
from pathlib import Path
import csv,json
import numpy as np
BASE=Path(__file__).resolve().parent;PROJECT=BASE.parents[1];ROOT=PROJECT.parent
OUT=ROOT/'reviews/external-comparison-20261103'
read=lambda p:json.loads(p.read_text())
design=read(OUT/'study_design.json');external=read(OUT/'index.json')['rows']
qrows=read(ROOT/'reviews/flow-noise-stress-20261102/stress_index.json')['rows']
srows=read(ROOT/'reviews/static-topk-baseline-20261103/baseline_index.json')['rows']
rows=external+[r for r in qrows+srows if r['seed'] in design['seeds'] and r['scenario']=='clean']
external_method=design['method'];methods=[external_method,'S0','M0','QSC'];metrics=design['primary']+design['secondary']
result={'design':design,'domains':{},'failures':[r for r in external if r['status']!='completed']}
seed_rows=[];table=[];deltas=[]
for ds in design['domains']:
    selected=[r for r in rows if r['dataset']==ds]
    native=[r for r in external if r['dataset']==ds]
    complete=all(r['status']=='completed' for r in native) and len(native)==len(design['seeds'])*3
    stats={};means={}
    for method in methods:
        mr=[r for r in selected if r['method']==method and r['status']=='completed']
        if len(mr)!=len(design['seeds'])*3: continue
        v=[]
        for seed in design['seeds']:
            sr=[r for r in mr if r['seed']==seed]
            assert len(sr)==3 and {r['strategy'] for r in sr}==set(design['strategies'])
            if method==external_method:
                for r in sr:
                    q=next(x for x in selected if x['method']=='QSC' and x['seed']==seed and x['strategy']==r['strategy'])
                    assert r['request_sha256']==q['request_sha256']
            x={k:float(np.mean([r['metrics'][k] for r in sr])) for k in metrics}
            v.append(x);seed_rows.append(dict(dataset=ds,method=method,seed=seed,**x))
        means[method]=v
        stats[method]={k:dict(mean=float(np.mean([x[k] for x in v])),sd=float(np.std([x[k] for x in v],ddof=1))) for k in metrics}
        st=stats[method];table.append(f"| {ds} | {method} | {100*st['full_recovery']['mean']:.1f} | {100*st['permission_recovery']['mean']:.1f} | {st['actual_feedback']['mean']:.1f} | {100*st['review_precision']['mean']:.1f} |")
    paired={}
    if complete:
        for method in [external_method,'S0','M0']:
            paired[method]={}
            for k in design['primary']:
                difference=np.array([a[k]-b[k] for a,b in zip(means['QSC'],means[method])])
                rng=np.random.default_rng(42);samples=rng.choice(difference,size=(10000,len(difference)),replace=True).mean(axis=1)
                lo,hi=np.quantile(samples,[.025,.975]);scale=1 if k=='actual_feedback' else 100
                paired[method][k]=dict(mean=float(difference.mean()),lo=float(lo),hi=float(hi),seed_deltas=difference.tolist())
                deltas.append(f"| {ds} | QSC − {method} | {k} | {scale*difference.mean():+.2f} | [{scale*lo:+.2f}; {scale*hi:+.2f}] |")
    result['domains'][ds]=dict(external_cohort_complete=complete,summary=stats,paired=paired)
(OUT/'comparison.json').write_text(json.dumps(result,indent=2))
with (OUT/'seed_metrics.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=['dataset','method','seed']+metrics);w.writeheader();w.writerows(seed_rows)
text='''# Kết quả so sánh với miner bên ngoài

Protocol được khóa trước khi chạy các seed 31138–31142: 5 seed × 3 chiến lược hold-out × 3 catalogue = 45 cell Xu–Stoller. Mỗi cell ghép đúng tape với S0/M0/QSC của cohort hiện có; đây không phải cohort xác nhận mới. Mỗi seed lấy trung bình ba chiến lược trước khi tổng hợp. Full/Permission/RP tính theo phần trăm; số lượt hỏi là trung bình trên một luồng 960 request.

XS-ACL-AHP dùng mã miner ACL TDSC 2015 của tác giả, với lớp chuyển bài toán và cùng hàm reviewer, K=10. Đây là **adapted author implementation**, không phải re-implementation và không phải tái lập thí nghiệm trong bài gốc. Chi tiết mapping và giới hạn tài nguyên ở `study_design.json`. Bằng chứng dương chưa đầy đủ được chuyển thành pseudo-ACL; giả định closed-world của learner này hạn chế khả năng suy rộng. Không coi đây là benchmark của miner log 2014 hay Rhapsody.

| Catalogue | Phương pháp | Full (%) | Permission (%) | Lượt hỏi | RP (%) |
|---|---|---:|---:|---:|---:|
'''+ '\n'.join(table)+'''

## Chênh lệch ghép cặp

CI percentile 95%, bootstrap 10.000 lần theo seed, RNG42. Recovery dùng điểm phần trăm; lượt hỏi dùng số câu hỏi. Chỉ có năm seed nên khoảng tin cậy cần được đọc với giới hạn mẫu nhỏ. Không ghép các seed/strategy thành quan sát độc lập. Không so trực tiếp số liệu công bố trong bài gốc.

| Catalogue | Cặp | Metric | Chênh lệch | CI95% |
|---|---|---|---:|---:|
'''+ '\n'.join(deltas)+f'''

## Tính đầy đủ và kiểm định

- Cell ngoài hoàn thành: {sum(r['status']=='completed' for r in external)}/{len(external)}; thất bại: {len(result['failures'])}.
- Nếu một domain có cell thất bại, không xuất ước lượng ghép cặp hoàn chỉnh cho domain đó và không gán recovery bằng 0 cho lần miner không hoàn thành.
- Kiểm tra từng native rule, từng câu hỏi, an toàn mỗi batch và tape: xem `final_audit.json`.
- S0 và M0 là đối chứng nội bộ; XS-ACL-AHP là đối chứng miner công bố bên ngoài. Bảng chỉ kết luận về các cấu hình và catalogue đã chạy.
- XS không chạy structural compaction; trong adapter này mining chỉ nhận log/cataloque, review và ranking chỉ đọc tập quyền hợp hiện tại và WSC của proposal gốc. Vì vậy bỏ structural compaction không đổi các metric đang so. Không báo final WSC cho native-language handles và không so thời gian hai engine từ các run song song.
'''
(OUT/'KET_QUA_DINH_LUONG.md').write_text(text)
print('ANALYSIS COMPLETE; failures',len(result['failures']))
