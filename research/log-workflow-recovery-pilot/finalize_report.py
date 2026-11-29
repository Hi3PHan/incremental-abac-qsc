"""Add deterministic, post-run explanatory examples without altering any result."""
import argparse,csv,gzip,json,hashlib,sys,statistics
from collections import defaultdict
from pathlib import Path
from datetime import datetime,timezone
SOURCE=Path(__file__).resolve().parent/'source'
sys.path[:0]=[str(SOURCE),str(SOURCE/'experiments')]
from completion_analysis import rule,evaluation_catalog
from src.incremental.policy import SemanticCache
from run_revision import write_json,sha_file


def gz(path):
    with gzip.open(path,'rt') as f:return json.load(f)


def first_grant(out,row,permission):
    folder=out/row['folder'];frames=gz(folder/'operational_trace.json.gz')
    ref=gz(folder/'evaluation_reference.json.gz');u,o=evaluation_catalog(ref);cache=SemanticCache()
    current=cache.policy([rule(r) for r in ref['initial_policy']],u,o)
    for b,frame in enumerate(frames):
        by={c['candidate_id']:c for c in frame['candidates']}
        for identity in frame['review_order']:
            if frame['outcomes'][identity]!='approved':continue
            cover=cache.rule(rule(by[identity]['rule']),u,o);new=cover-current
            if permission in new:return dict(batch=b,candidate_id=identity,rule=by[identity]['rule'],
                source_subjects=by[identity]['source_subjects'],source_objects=by[identity]['source_objects'],
                ancestry=frame['generation'].get('ancestry',{}).get(identity),
                target_ids=[t['target_id'] for t in ref['targets'] if permission in {tuple(p) for p in t['delta']}])
            current|=new
    return None


def read_csv(path):
    with path.open() as f:return list(csv.DictReader(f))


def save_csv(path,rows):
    with path.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def rule_text(r):
    side=lambda xs:' ∧ '.join(k+'∈{'+','.join(map(str,v))+'}' for k,v in xs) or 'true'
    return 'subject('+side(r['subject_conditions'])+'); object('+side(r['object_conditions'])+'); action='+','.join(r['actions'])


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args();out=a.output.resolve()
    path=out/'BAO_CAO_PILOT.md';original=path.read_text();marker='## Giải thích các thay đổi quan sát được'
    saved=out/'report_generation_original.md'
    if saved.exists():original=saved.read_text()
    else:saved.write_text(original)
    original_hash=sha_file(saved);lines=['',marker,'',
        'Các ví dụ được lấy theo thứ tự seed/strategy/profile cố định từ ledger đầy đủ. Chúng mô tả hành vi thực nghiệm; không thay thế mean/CI và không được dùng để chọn lại tham số.','']
    decisions=json.loads((out/'default_decision.json').read_text())
    for d in decisions['decisions']:
        failed=[ds+':'+','.join(k for k,v in g.items() if not v) for ds,g in d['guards'].items() if not all(g.values())]
        lines.append(f"- **{d['profile']}**: Δ permission eDocument {d['edocument_permission_gain_pp']:+.3f}pp, tăng ở {d['positive_edocument_seeds']}/6 seed. Guard không đạt: {'; '.join(failed) if failed else 'không có'}. Đủ điều kiện: {d['eligible']}.")
    cis=read_csv(out/'paired_confidence_intervals.csv')
    lines+=['','P-all có tín hiệu thuận lợi nhất nhưng không đủ tính lặp lại theo tiêu chí đã khóa. Không hạ ngưỡng 4/6 seed sau khi thấy kết quả. N loại clipping ở lần xếp hạng đầu batch nhưng không cải thiện recovery: giảm clipping riêng lẻ chưa chứng minh là sửa được điểm nghẽn.','',
        '| So với M0, eDocument | Δ permission (pp) | CI95% ghép cặp, thăm dò (pp) |',
        '|---|---:|---:|']
    for pf in ['N','P-all','N+P-all']:
        r=next(r for r in cis if r['dataset']=='edocument' and r['against']=='M0' and r['profile']==pf and r['metric']=='target_coverage_micro')
        lines.append(f"| {pf} | {100*float(r['delta']):+.3f} | [{100*float(r['ci_low']):+.3f}; {100*float(r['ci_high']):+.3f}] |")
    seeds=read_csv(out/'pilot_seed_metrics.csv');by_seed={(r['seed'],r['profile']):r for r in seeds if r['dataset']=='edocument'}
    lines+=['','Chênh lệch permission eDocument từng seed (pp); mọi seed giảm đều được giữ:','',
        '| Seed | N−M0 | P-all−M0 | N+P-all−M0 |','|---|---:|---:|---:|']
    for seed in sorted({r['seed'] for r in seeds}):
        base=float(by_seed[seed,'M0']['target_coverage_micro'])
        lines.append('| '+seed+' | '+' | '.join(f"{100*(float(by_seed[seed,pf]['target_coverage_micro'])-base):+.3f}" for pf in ['N','P-all','N+P-all'])+' |')
    lines+=['','Các tỷ lệ permission trong bảng chính dùng micro trong từng stream rồi mean strategy/seed. Tỷ lệ pooled có thể khác đáng kể khi quy mô delta quyền giữa stream khác nhau; không thay endpoint đã khóa bằng pooled ratio. Xem [bảng summary có cột pooled riêng](pilot_summary.csv).']
    rows=list(csv.DictReader((out/'candidate_rank_changes.csv').open()))
    valid=sorted([r for r in rows if r['dataset']=='edocument' and r['valid_at_this_batch']=='True'],key=lambda r:(int(r['seed']),r['strategy'],r['profile'],int(r['batch']),r['candidate_id']))
    selected=[]
    for direction in ['up','down']:
        matches=[r for r in valid if r['profile']=='N' and r['same_candidate_pool']=='True' and r['same_policy_before_review']=='True'
            and (int(r['new_rank'])<int(r['M0_rank']))==(direction=='up')]
        crossing=[r for r in matches if (int(r['new_rank'])<=10)!=(int(r['M0_rank'])<=10)]
        if crossing:matches=crossing
        if matches:selected.append(matches[0])
    if selected:
        lines+=['','Ví dụ candidate hợp lệ đổi hạng trên eDocument:','']
        for r in selected:
            lines.append(f"- {r['profile']}, seed{r['seed']}, {r['strategy']}, batch{r['batch']}: {r['candidate_id']}, hạng M0 {r['M0_rank']} → {r['new_rank']}; cùng pool={r['same_candidate_pool']}, cùng policy trước review={r['same_policy_before_review']}.")
    lines+=['','Đây là hạng ban đầu. K=10 là số feedback thực nhận; thuật toán xếp hạng lại sau mỗi approval nên không đồng nhất top-10 ban đầu với danh sách review. Batch trong ledger bắt đầu từ 0.','',
        '| Profile | Seed/strategy/batch | Candidate đổi review | Kết quả M0 → profile | Cùng policy/pool trước review |',
        '|---|---|---|---|---|']
    reviews=read_csv(out/'review_changes.csv');review_examples=[]
    for pf in ['N','P-all','N+P-all']:
        v=[r for r in reviews if r['dataset']=='edocument' and r['profile']==pf and ((r['M0_outcome']=='approved')!=(r['profile_outcome']=='approved'))]
        v.sort(key=lambda r:(r['same_policy']!='True',r['same_pool']!='True',int(r['seed']),r['strategy'],int(r['batch']),r['candidate_id']))
        if v:
            r=v[0];review_examples.append(r)
            lines.append(f"| {pf} | {r['seed']}/{r['strategy']}/{r['batch']} | {r['candidate_id']} | {r['M0_outcome'] or 'không review'} → {r['profile_outcome'] or 'không review'} | {r['same_policy']}/{r['same_pool']} |")
    lines+=['','Cùng policy/pool ở đầu batch giúp phân biệt thay đổi chọn review với thay đổi trajectory trước đó. Sau approval đầu tiên trong batch, policy nội bộ có thể phân kỳ; ledger này mô tả quan sát, không quy mọi khác biệt cho một raw feature riêng.']
    rights=sorted(gz(out/'permission_changes.json.gz'),key=lambda r:(r['dataset']!='edocument',r['dataset'],r['seed'],r['strategy'],r['profile']))
    native=json.loads((out/'raw_pilot_index.json').read_text())['rows']
    by={(r['dataset'],r['seed'],r['strategy'],r['method']):r for r in native}
    evidence=[]
    lines+=['','Lượt quyền mục tiêu tăng/mất so M0 trên eDocument (khử trùng trong từng stream, không phải quyền nghiệp vụ độc lập giữa các stream):','',
        '| Profile | Phục hồi thêm | Bỏ lỡ | Net pooled count |','|---|---:|---:|---:|']
    for r in read_csv(out/'permission_change_summary.csv'):
        if r['dataset']=='edocument':lines.append(f"| {r['profile']} | {r['gained_right_occurrences']} | {r['lost_right_occurrences']} | {int(r['gained_right_occurrences'])-int(r['lost_right_occurrences']):+} |")
    for pf in ['N','P-all','N+P-all']:
        for kind,label in [('gained_target_permissions','phục hồi thêm'),('lost_target_permissions','bỏ lỡ so với M0')]:
            case=next((r for r in rights if r['dataset']=='edocument' and r['profile']==pf and r[kind]),None)
            if not case:continue
            perm=tuple(case[kind][0]);profile=case['profile'] if kind.startswith('gained') else 'M0'
            witness=first_grant(out,by[case['dataset'],case['seed'],case['strategy'],profile],perm)
            assert witness is not None,('Permission has no approval witness',case,perm)
            evidence.append(dict(kind=kind,case={k:case[k] for k in ['dataset','seed','strategy','profile']},permission=perm,witness=witness))
            ancestry=witness['ancestry'] or {}
            origin=(f" Là child generalize từ {ancestry['parent']}." if ancestry.get('parent') else
                    (' Có nguồn partition; provenance đầy đủ trong JSON ví dụ.' if ancestry else ''))
            lines+=['',f"- **{pf}, quyền {label}**: seed{case['seed']}, {case['strategy']}, `{list(perm)}`; thuộc target {witness['target_ids']}. Profile {profile} cấp lần đầu ở batch{witness['batch']} qua `{witness['candidate_id']}`. Rule: {rule_text(witness['rule'])}. Evidence nguồn: subject {witness['source_subjects']}, object {witness['source_objects']}."+origin]
    write_json(out/'report_permission_examples.json',evidence)
    write_json(out/'report_review_examples.json',review_examples)
    targets=read_csv(out/'target_changes.csv')
    lines+=['','Thay đổi full target, so với M0 (mỗi target trong một stream là một case):','',
        '| Domain | Profile | Chuyển chưa full→full | Chuyển full→chưa full |','|---|---|---:|---:|']
    for ds in ['edocument','workforce','university']:
        for pf in ['N','P-all','N+P-all']:
            rs=[r for r in targets if r['dataset']==ds and r['profile']==pf]
            gain=sum(r['M0_full']=='0' and r['profile_full']=='1' for r in rs);lost=sum(r['M0_full']=='1' and r['profile_full']=='0' for r in rs)
            lines.append(f'| {ds} | {pf} | {gain} | {lost} |')
    lines+=['','University/eDocument có 36 target quan sát được mỗi profile; Workforce có 34 vì hai holdout yêu cầu không tạo delta quyền khả dụng trong catalogue ở hai stream. Không sinh lại case hay thay seed. Full recovery chính vẫn là mean strategy trong seed; pooled full target count báo riêng.','',
        '## Hạch toán chi phí quan sát được','',
        'Không profile đủ điều kiện nên panel timing serial được bỏ qua. Bảng dưới là mean mỗi stream chất lượng đã chạy đồng thời và có trace; chỉ dùng mô tả chi phí, không suy ra speedup hoặc Pareto runtime. `cache requests` là hits+misses của cache chính do engine xuất, bao gồm phần reference/evaluation/reviewer mô phỏng dùng chung cache; không coi toàn bộ là semantic calls của riêng generator. `partition requests` là số semantic requests riêng nhánh partition, đã có trong generation trace. Counter cache chính không bao gồm cache độc lập của kiểm chứng hậu kiểm hoặc mọi bản sao tạm trong review.','',
        '| Domain | Profile | Main cache requests | Cache misses | Partition requests | Triage (s) | Mining (s) | Scoring (s) | Review (s) | Compaction (s) | Evaluation (s) | Trace (s) |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    semantic=[]
    for row in native:
        frames=gz(out/row['folder']/'operational_trace.json.gz');cache=row['semantic_cache']
        semantic.append(dict(dataset=row['dataset'],seed=row['seed'],strategy=row['strategy'],profile=row['method'],
            main_cache_requests=cache['hits']+cache['misses'],main_cache_hits=cache['hits'],main_cache_misses=cache['misses'],
            main_cache_evictions=cache['evictions'],partition_semantic_requests=sum(f['generation'].get('partition_semantic_requests',0) for f in frames)))
    save_csv(out/'semantic_calls.csv',semantic)
    for ds in ['edocument','workforce','university']:
        for pf in ['M0','N','P-all','N+P-all']:
            rs=[r for r in native if r['dataset']==ds and r['method']==pf];ss=[r for r in semantic if r['dataset']==ds and r['profile']==pf]
            counts=[statistics.mean(r[k] for r in ss) for k in ['main_cache_requests','main_cache_misses','partition_semantic_requests']]
            seconds=[statistics.mean(r.get(k,0) for r in rs) for k in ['triage_seconds','mining_seconds','scoring_seconds','review_seconds','compaction_seconds','evaluation_seconds','observation_seconds']]
            lines.append('| '+ds+' | '+pf+' | '+' | '.join(f'{v:.1f}' for v in counts)+' | '+' | '.join(f'{v:.3f}' for v in seconds)+' |')
    lines+=['','[Semantic calls/cache từng ô](semantic_calls.csv) và [chi phí từng khối](phase_costs.csv) giữ số liệu gốc. Trace là overhead đo được trong các lời gọi ranking; nó nằm trong khoảng thời gian engine đã đo, không cộng lại với các phase để tạo tổng. Semantic checks bắt buộc để tính NewAllow, review và compaction vẫn thuộc chi phí thuật toán. Không có phép đo serial sạch trong vòng này để kết luận mức tăng/giảm runtime.']
    lines+=['','Kiểm chứng và dữ liệu gốc: [audit độc lập](independent_delivery_audit.json), [ví dụ quyền và rule](report_permission_examples.json). Source engine gốc được giữ nguyên từng byte; các khác biệt preset chỉ nằm ở hai trường cấu hình đã đăng ký.']
    path.write_text(original+'\n'.join(lines)+'\n')
    completion=json.loads((out/'completion.json').read_text());completion['generated_report_sha256']=original_hash;completion['report_sha256']=sha_file(path);completion['editorial_examples_only']=True
    write_json(out/'completion.json',completion)
    write_json(out/'report_editorial_review.json',dict(recorded_at_utc=datetime.now(timezone.utc).isoformat(),
        source_sha256=completion['source_sha256'],original_report_sha256=original_hash,final_report_sha256=sha_file(path),
        formatter_sha256=sha_file(Path(__file__)),algorithm_config_thresholds_or_results_changed=False))
    print('Report examples appended; no scientific results or decision rules changed')


if __name__=='__main__':main()
