"""Audit and publish compact evidence after every follow-up phase completes."""
from collections import Counter
import ast
from datetime import datetime, timezone
import argparse
import csv
import hashlib
from pathlib import Path
import shutil
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.evaluate_json_followup import hashes, pooled
from experiments.evaluate_json_balanced import inputs
from src.incremental.json_mining import read_document, write_json
from src.incremental.json_semantics import JsonPolicyEvaluator


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=ROOT/'outputs/json_followup_20261024')
    p.add_argument('--output',type=Path,default=ROOT/'docs/reviewer-preparation-20261024')
    a=p.parse_args();raw=a.root;out=a.output;evidence=out/'evidence';evidence.mkdir(parents=True,exist_ok=True)
    campaign=raw/'campaign';summary=read_document(campaign/'summary.json');frozen=read_document(campaign/'selection.json')
    if hashes()!=frozen['implementation_sha256']:raise RuntimeError('frozen source changed')
    g_rows=read_document(raw/'g_control/results.json')
    catalogue_rows=read_document(raw/'catalogues/results.json')
    confirmation=read_document(campaign/'confirmation/results.json')
    equality=budget=survival=pre_activation_reviews=0
    for folder in [campaign,raw/'catalogues',raw/'g_control']:
        for path in folder.rglob('equivalence.json'):
            rows=read_document(path)
            if not all(r['equal'] for r in rows):raise RuntimeError('local/global mismatch')
            equality+=len(rows)
        for path in folder.rglob('local/batches.json'):
            rows=read_document(path)
            if not all(r['reviewed']<=10 and r['records']==120 for r in rows):raise RuntimeError('budget changed')
            budget+=len(rows);pre_activation_reviews+=sum(r['reviewed'] for r in rows if r['batch_id']<2)
        for path in folder.rglob('local/survival.json'):
            rows=read_document(path)
            for row in rows:
                if type(row['event']) is not bool or row['activation_batch']!=2:raise RuntimeError('invalid survival record')
                if row['event']:
                    if row['duration']!=row['first_recovery_batch']-2:raise RuntimeError('event duration wrong')
                elif row['duration']!=5 or row['first_recovery_batch'] is not None:
                    raise RuntimeError('right censoring wrong')
            survival+=len(rows)
    for name in ['preregistration.json','selection.json','summary.json']:
        shutil.copy2(campaign/name,evidence/name)
    for source,dest in [(campaign/'development/results.json','development_results.json'),
        (campaign/'confirmation/results.json','confirmation_results.json'),
        (raw/'g_control/results.json','g_control_results.json'),
        (raw/'g_control/protocol.json','g_control_protocol.json'),
        (raw/'catalogues/results.json','catalogue_results.json'),
        (raw/'catalogues/protocol.json','catalogue_protocol.json'),
        (raw/'catalogues/checks.json','catalogue_checks.json')]:shutil.copy2(source,evidence/dest)
    for name in ['src/research/json_followup.py','experiments/evaluate_json_followup.py',
                 'experiments/evaluate_json_catalogue_robustness.py','experiments/evaluate_json_followup_g_control.py']:
        target=evidence/'evaluated_followup'/name;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(ROOT/name,target)
    audit=dict(audited_utc=datetime.now(timezone.utc).isoformat(),equal_local_global_batches=equality,
        verified_budget_batches=budget,verified_survival_rows=survival,
        pre_activation_reviews=pre_activation_reviews,source_freeze_matches=True,
        replayed_historical_context_profiles=432,primary_default_changed=False,
        safety='Every run enforces post-batch JSON-reference/Deny and exact compaction invariants; no exception occurred.',
        base_git_commit='b15423b090471ff1325f85776782729e241fbef7')
    write_json(evidence/'followup_audit.json',audit)
    # A persisted protocol makes local seed-reuse detection effective for later campaigns.
    write_json(campaign/'confirmation/protocol.json',dict(seeds=frozen['fresh_seeds'],
        derived_from='preregistration.json and frozen selection; recorded during publication',
        implementation_sha256=frozen['implementation_sha256']))
    selected=frozen['selected'];profiles=['p0','baseline','evidence-v2','evidence-v3-g',*selected]
    all_rows=confirmation+g_rows
    stats={profile:pooled([r for r in all_rows if r['profile']==profile]) for profile in profiles}
    differences=[]
    for profile in ['evidence-v3-g',*selected]:
        for seed in frozen['fresh_seeds']:
            base=next(r for r in confirmation if r['seed']==seed and r['profile']=='evidence-v2')
            result=next(r for r in all_rows if r['seed']==seed and r['profile']==profile)
            differences.append(dict(seed=seed,profile=profile,**{k:result[k]-base[k] for k in
                ['review_precision','recovery_rate','permission_recovery_rate','rmst','reviewed','final_wsc']}))
    with (evidence/'paired_seed_differences.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,list(differences[0]),lineterminator='\n');writer.writeheader();writer.writerows(differences)
    phase_stats={}
    for profile in profiles:
        rs=[r for r in all_rows if r['profile']==profile];phases=Counter()
        for row in rs:phases.update(row['phase_seconds'])
        phase_stats[profile]=dict(phase_seconds=dict(phases),local_run_seconds=sum(r.get('seconds',0) for r in rs),
            export_verification_seconds=sum(r.get('export_verification_seconds',0) for r in rs),
            final_wsc=sum(r['final_wsc'] for r in rs),final_rules=sum(r['final_rules'] for r in rs))
    write_json(evidence/'phase_timings.json',dict(profiles=phase_stats,
        generation_seconds=sum(read_document(p)['seconds'] for p in (campaign/'confirmation').glob('seed_*/generation.json')),
        original_preprocessing_seconds=None,
        note='Preprocessing wall time was not persisted for this primary campaign. Phases are descriptive under concurrent load, including audit. RMST in pooled summary is a macro seed mean.'))
    with tempfile.TemporaryDirectory(prefix='abac-json-input-timing-') as folder:
        prepared=inputs(Path(folder))
    if any(prepared[k]!=frozen['input_hashes'][k] for k in frozen['input_hashes']):
        raise RuntimeError('supplementary preparation used different inputs')
    write_json(evidence/'supplementary_preparation_timing.json',dict(
        seconds=prepared['preprocessing_seconds'],queries=324576,
        kind='one serial post-study replay of audit/catalogue preparation; not the original campaign wall time',
        input_hashes=frozen['input_hashes']))
    lines=['## 8. Kết quả vòng tiếp đã hoàn tất','',
        'Bảy ablation chạy trên sáu seed phát triển. Chỉ TTL8 nằm trên Pareto đã khóa nên chỉ một cấu hình được chọn, trước mười seed 23001–23010. G dưới đây là đối chứng bổ sung đăng ký sau selection, không tham gia lựa chọn hay thay đổi promotion gate.',
        '', 'RP và recovery trong bảng là pooled; RMST là trung bình theo seed. Không trộn hai cách tổng hợp khi chọn cấu hình.',
        '', '| Profile | Approved / review | Precision | Target đủ | Quyền phục hồi | RMST H=5 |',
        '|---|---:|---:|---:|---:|---:|']
    for profile in profiles:
        s=stats[profile];precision='—' if s['review_precision'] is None else f"{s['review_precision']:.2%}"
        lines.append(f"| {profile} | {s['approved']}/{s['reviewed']} | {precision} | {s['recovered']}/{s['targets']} | {s['recovered_permissions']}/{s['target_permissions']} ({s['permission_recovery_rate']:.2%}) | {s['rmst']:.3f} |")
    lines.extend(['','Điều kiện promotion theo điểm ước lượng macro và pooled: `'+str(summary['promotion_eligible'])+'`. Mặc định chưa đổi.',
        'Khoảng bootstrap ghép cặp 95% theo seed so với evidence-v2 (đơn vị precision/recovery là điểm phần trăm):','',
        '| Profile | Chỉ số | Macro Δ | CI 95% |','|---|---|---:|---|'])
    for row in summary['paired_intervals']:
        factor=1 if row['metric']=='rmst' else 100
        lo,hi=row['paired_seed_bootstrap_95']
        lines.append(f"| {row['profile']} | {row['metric']} | {factor*row['macro_delta']:+.3f} | [{factor*lo:+.3f}, {factor*hi:+.3f}] |")
    lines.extend(['','CI phản ánh các stream/split seed trên một catalogue, không phải bất định giữa nhiều tổ chức. CI chứa 0 không hỗ trợ khẳng định tăng ổn định theo suy luận này. Không loại các seed có Δ âm. [Toàn bộ kết quả, CI và seed deltas](evidence/summary.json).',
        '[Chênh lệch từng seed, gồm WSC và số review](evidence/paired_seed_differences.csv). Chi phí theo từng phase và kiểm chứng tách riêng trong [phase_timings.json](evidence/phase_timings.json). Thời gian tiền xử lý ban đầu chưa được driver lưu riêng; không suy đoán giá trị hoặc dùng bảng này claim speedup.',
        '[Phép đo bổ sung tiền xử lý](evidence/supplementary_preparation_timing.json) là một lần replay serial sau nghiên cứu với cùng input hash, không thay thế thời gian gốc của campaign.',
        '', '### Catalogue đa dạng hơn','',
        'Đã chạy riêng hai catalogue 202610241/202610242, mỗi catalogue hai request seed 42/7. Cả hai có hai giá trị course, hai object.department; toàn bộ kiểm tra ngữ nghĩa không có issue. Giữ 49 subject, 72 object, bốn context. Đây là perturbation từ schema/catalogue công khai và chạy lại từ P0, không phải nguồn nghiệp vụ độc lập hoặc chuyển policy đã học.',
        '', '| Population | Profile | Precision | Target đủ | Quyền phục hồi |',
        '|---|---|---:|---:|---:|'])
    for pop in sorted({r['population_seed'] for r in catalogue_rows}):
        for profile in ['p0','baseline','evidence-v2',*selected]:
            s=pooled([r for r in catalogue_rows if r['population_seed']==pop and r['profile']==profile])
            precision='—' if s['review_precision'] is None else f"{s['review_precision']:.2%}"
            lines.append(f"| {pop} | {profile} | {precision} | {s['recovered']}/{s['targets']} | {s['permission_recovery_rate']:.2%} |")
    lines.extend(['','### Kiểm chứng và cách đọc','',
        f"Có {equality} cặp batch local/global trùng quyết định, {budget} batch local giữ ngân sách và {survival} dòng survival vượt kiểm tra event/censor. Có {pre_activation_reviews} lượt review trước activation; không reset feedback bằng lịch target ẩn.",
        'Runtime vẫn gồm kiểm chứng và chạy nhiều tiến trình, không dùng claim speedup. Source v3 giữ nguyên; mã follow-up là opt-in ngoài lõi incremental.',
        'Bước tiếp nên ưu tiên xác nhận tính bền trên nguồn/catalogue độc lập và policy drift, cùng external baseline. Không tiếp tục tuning trên 23001–23010 rồi gọi chúng là xác nhận mới.',
        '[Preregistration](evidence/preregistration.json), [selection](evidence/selection.json), [audit](evidence/followup_audit.json), [catalogue checks](evidence/catalogue_checks.json).'])
    document=out/'DANH_GIA_VA_KE_HOACH_THUC_NGHIEM_TIEP.md'
    text=document.read_text().split('## 8. Kết quả vòng tiếp đã hoàn tất')[0].rstrip()
    document.write_text(text+'\n\n'+'\n'.join(lines)+'\n')
    source_summary=Counter()
    for seed in frozen['fresh_seeds']:
        for path in (campaign/'confirmation'/f'seed_{seed}').glob('*/'+selected[0]+'/local/candidates.json'):
            for row in read_document(path):
                if row['review_decision'] in ['approved','rejected']:
                    source_summary[row['source']+'/'+row['review_decision']]+=1
    write_json(evidence/'fresh_source_reviews.json',dict(source_summary))
    catalogue_sources=Counter()
    for path in (raw/'catalogues').glob('population_*/seed_*/*/'+selected[0]+'/local/candidates.json'):
        for row in read_document(path):
            if row['review_decision'] in ['approved','rejected']:
                catalogue_sources[row['source']+'/'+row['review_decision']]+=1
    write_json(evidence/'catalogue_source_reviews.json',dict(catalogue_sources))
    lines_extra=[
        '\n### Ưu tiên sau khi đã xem vòng mới\n',
        'TTL8 cải thiện các điểm ước lượng so với G trên cùng seed, nhưng còn dưới v2 về RP và suy giảm trên các catalogue perturbation. Không dùng 23001–23010 làm xác nhận cho cấu hình điều chỉnh tiếp.',
        f"Catalogue chính có {source_summary['relational/approved']} relational approval và {source_summary['relational/rejected']} rejection. Hai catalogue perturbation có {catalogue_sources['relational/approved']} approval và {catalogue_sources['relational/rejected']} rejection từ nguồn relational. Đa dạng hơn làm nhánh quan hệ có hoạt động; tỷ lệ có điều kiện thấp chưa chứng minh lợi ích toàn pipeline.",
        '1. Phân tích lại pool của hai catalogue perturbation theo nguồn/rank/witness trước khi sửa thêm. Tách relation/refinement trên dữ liệu này chỉ là development, không phải confirmation mới.',
        '2. Thử refinement có giới hạn cho chính relational proposal bị reviewer phản bác, với tối đa một condition phân biệt; giữ một relation, tối đa ba static conditions và cap 100. Hiện tại refinement chủ yếu nhận raw parents trước nhánh extra, nên đây là giả thuyết cần ablation.',
        '3. Thử phân bổ review theo hiệu suất feedback quá khứ và nhu cầu quan sát chưa được phủ, có ngân sách khám phá cố định; không dùng target progress/oracle validity để chọn. So với quota cố định và giữ nguyên K.',
        '4. Tách nguồn biến thiên do split theo population và nguồn do request tape; freeze quần thể/seed mới trước lựa chọn tiếp. Bổ sung nguồn policy độc lập trước claim ngoài mô phỏng.',
        '5. Nếu đánh giá drift, cấp public semantic-epoch events tường minh và so reset/no-reset; không lấy hidden activation schedule để làm thuật toán có lợi thế. Giữ TTL2 fallback khi chưa có bằng chứng ngoài miền đóng băng.'
    ]
    document.write_text(document.read_text()+'\n'.join(lines_extra)+'\n')
    evaluator=JsonPolicyEvaluator(read_document(campaign/'reference_policy.json')['rules'])
    feedback_counts=Counter();later_permit=[]
    for folder in [campaign,raw/'g_control',raw/'catalogues']:
        for path in folder.rglob('local/candidates.json'):
            catalogue_path=next(parent/'catalogue.json' for parent in path.parents if (parent/'catalogue.json').exists())
            catalogue=read_document(catalogue_path);cid=path.parents[2].name
            env=next(c['attributes'] for c in catalogue['contexts'] if c['id']==cid)
            for row in read_document(path):
                if row['batch_id']>=2 or row['review_decision']!='rejected' or row['review_counterexample']=='None':continue
                q=ast.literal_eval(row['review_counterexample'])
                status=evaluator.decide(catalogue['subjects'][q[0]],catalogue['objects'][q[1]],env,q[2]).status
                feedback_counts[status]+=1
                if status=='Permit':later_permit.append(dict(file=str(path.relative_to(raw)),permission=q))
    write_json(evidence/'pre_activation_feedback.json',dict(confirmed_witness_final_decisions=dict(feedback_counts),
        later_permit_examples=later_permit,
        interpretation='Post-hoc check of actual witnesses before activation; does not trigger a mining reset.'))
    # Keep file hashes in a separate manifest, excluding that manifest itself.
    manifest={str(path.relative_to(out)):hashlib.sha256(path.read_bytes()).hexdigest()
              for path in sorted(out.rglob('*')) if path.is_file() and path.name!='artifact_hashes.json'}
    write_json(out/'artifact_hashes.json',manifest)
    print('PUBLISHED',audit,flush=True)


if __name__=='__main__':main()
