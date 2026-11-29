"""Post-run metrics and fixed primary comparison; never used by discovery."""
from collections import defaultdict,Counter
from pathlib import Path
import csv,gzip,json,statistics,time
import numpy as np
from completion_analysis import aggregate,audit_operational,evaluation_catalog,rule,METRICS
from evidence_core_analysis import normalize_row,reference,write_gz
from run_revision import write_csv,write_json,sha_file
from src.incremental.policy import SemanticCache

PROFILES=['M0','Q-only','M0+Q']
DOMAINS=['university','workforce','edocument']
STRATEGIES=['tail','diverse','random']


def gz(p):
    with gzip.open(p,'rt') as f:return json.load(f)


def comparisons(output,rows,seeds,stage):
    intervals=[];regressions=[]
    lookup={(r['dataset'],r['seed'],r['strategy'],r['profile']):r for r in rows}
    for ds in DOMAINS:
        for p in ['Q-only','M0+Q']:
            for metric in METRICS:
                control={r['seed']:r.get(metric) for r in seeds if r['dataset']==ds and r['profile']=='M0'}
                variant={r['seed']:r.get(metric) for r in seeds if r['dataset']==ds and r['profile']==p}
                ids=sorted(control);assert ids==sorted(variant) and len(ids)==6
                if any(control[s] is None or variant[s] is None for s in ids):
                    intervals.append(dict(dataset=ds,profile=p,metric=metric,mean=None,ci_low=None,ci_high=None,status='NA seed retained; no silent omission'))
                else:
                    a=np.asarray([variant[s]-control[s] for s in ids]);rng=np.random.default_rng(42)
                    draws=a[rng.integers(0,6,size=(10000,6))].mean(axis=1)
                    intervals.append(dict(dataset=ds,profile=p,against='M0',metric=metric,mean=float(a.mean()),
                        ci_low=float(np.quantile(draws,.025)),ci_high=float(np.quantile(draws,.975)),
                        positive=int(sum(a>1e-12)),negative=int(sum(a< -1e-12)),ties=int(sum(abs(a)<=1e-12)),
                        status='Exploratory paired seed percentile bootstrap;10000;RNG42'))
                for s in ids:
                    for st in STRATEGIES:
                        a=lookup[ds,s,st,p].get(metric);b=lookup[ds,s,st,'M0'].get(metric)
                        if a is None or b is None:continue
                        adverse=(a>b+1e-12) if metric in ['rmst_h3','final_policy_wsc'] else (a<b-1e-12) if metric in ['review_precision','heldout_recovery_rate','target_coverage_macro','target_coverage_micro'] else False
                        if adverse:regressions.append(dict(dataset=ds,seed=s,strategy=st,profile=p,metric=metric,control=b,variant=a,delta=a-b))
    write_csv(output/f'{stage}_paired_confidence_intervals.csv',intervals)
    write_csv(output/f'{stage}_all_regressions.csv',regressions)


def decision(output,rows,summary,seeds,stage):
    by={(r['dataset'],r['profile']):r for r in summary};reports={}
    audit=json.loads((output/f'{stage}_independent_audit.json').read_text())
    correct=len(rows)==162 and audit['status']=='passed' and all(r['status']=='completed' and r['correctness_passed'] for r in rows)
    for p in ['M0+Q','Q-only']:
        gain=by['edocument',p]['target_coverage_micro']-by['edocument','M0']['target_coverage_micro']
        variants={r['seed']:r['target_coverage_micro'] for r in seeds if r['dataset']=='edocument' and r['profile']==p}
        controls={r['seed']:r['target_coverage_micro'] for r in seeds if r['dataset']=='edocument' and r['profile']=='M0'}
        positive=sum(variants[s]>controls[s]+1e-12 for s in controls)
        reports[p]=dict(edocument_permission_gain_pp=100*gain,positive_seeds=positive,
            dev_gate=correct and gain>1e-12 and positive>=2,
            pilot_gate=correct and gain>=.01-1e-12 and positive>=4,
            tradeoffs={ds:{k:(by[ds,p][k]-by[ds,'M0'][k] if by[ds,p].get(k) is not None and by[ds,'M0'].get(k) is not None else None) for k in METRICS} for ds in DOMAINS})
    result=dict(stage=stage,status='completed',main_profile='M0+Q',correctness_passed=correct,profiles=reports,
        proceed=stage=='dev' and reports['M0+Q']['dev_gate'],
        eligible=stage=='pilot' and reports['M0+Q']['pilot_gate'],
        secondary_profile_can_replace_primary=False,quality_nonregression_guards_applied=False,
        default_changed=False,workflow_adopted=False,confirmation_run=False)
    write_json(output/f'{stage}_decision.json',result);return result


def mechanism_case(task):
    root,group,stage=task;out=Path(root);streams={};costs=[];batch_rows=[];examples=[]
    for row in group['rows']:
        folder=out/row['folder'];frames=gz(folder/'operational_trace.json.gz');ref=gz(folder/'evaluation_reference.json.gz')
        policies=json.loads((folder/'batch_policies.json').read_text());users,objects=evaluation_catalog(ref)
        cache=SemanticCache(maxsize=16);sem=lambda rs:cache.policy([rule(r) for r in rs],users,objects)
        before=sem(ref['initial_policy']);truths=[sem(x) for x in ref['ground_truth']]
        stream=dict(row=row,frames=frames,policies=policies,ref=ref,initial=set(before),final=sem(policies[-1]))
        for b,f in enumerate(frames):
            R=set().union(*(set(map(tuple,t['delta'])) for t in ref['targets'] if t['activation']<=b))-before
            union=set();valid=[];valid_unreviewed=[];origins=f['generation'].get('candidate_origins',{})
            for c in f['candidates']:
                new=cache.rule(rule(c['rule']),users,objects)-before
                if new and new<=truths[b]:
                    union|=new&R;valid.append(c['candidate_id'])
                    if c['candidate_id'] not in f['review_order']:valid_unreviewed.append(c['candidate_id'])
            after=sem(policies[b]);actual=(after-before)&R
            approvals=[i for i in f['review_order'] if f['outcomes'][i]=='approved']
            batch_rows.append(dict(dataset=row['dataset'],seed=row['seed'],strategy=row['strategy'],profile=row['method'],batch=b,
                R=len(R),correct_pool_residual=len(union),actual_approved_residual=len(actual),
                valid_candidates=len(valid),valid_unreviewed=len(valid_unreviewed),reviewed=len(f['review_order']),approved=len(approvals),
                reviewed_Q=sum(origins.get(i,'M0')=='Q' for i in f['review_order']),approved_Q=sum(origins.get(i,'M0')=='Q' for i in approvals)))
            before=after
        account=json.loads((folder/'scope_accounting.json').read_text());costs.append(dict(dataset=row['dataset'],seed=row['seed'],strategy=row['strategy'],profile=row['method'],
            **account['phase_totals'],offline_audit_seconds=json.loads((folder/'offline_diagnostic.json').read_text())['offline_verification_seconds'],
            worker_cumulative_peak_rss_kib=account['worker_cumulative_peak_rss_kib']))
        streams[row['method']]=stream
    m0=streams['M0'];paired=[]
    for p in ['Q-only','M0+Q']:
        s=streams[p];gained=s['final']-m0['final'];lost=m0['final']-s['final']
        targets=[]
        for t in s['ref']['targets']:
            delta=set(map(tuple,t['delta']));targets.append(dict(target=t['target_id'],activation=t['activation'],
                gained=sorted(delta&gained),lost=sorted(delta&lost),M0_recovered=len(delta&m0['final']),variant_recovered=len(delta&s['final'])))
        diverted=0;diverted_approved=0;operational_differences=0;covered_evidence_absence=0
        for b,(a,v) in enumerate(zip(m0['frames'],s['frames'])):
            baseline=set(a['review_order']);variant_new=[i for i in v['review_order'] if i not in baseline]
            diverted+=len(variant_new);diverted_approved+=sum(v['outcomes'][i]=='approved' for i in variant_new)
            ar={r['id']:r for r in a['records']};vr={r['id']:r for r in v['records']}
            for identity,original in ar.items():
                other=vr[identity]
                if original['decision']!=other['decision']:operational_differences+=1
                if original['decision']=='Deny' and other['decision']=='Permit':covered_evidence_absence+=1
        paired.append(dict(dataset=s['row']['dataset'],seed=s['row']['seed'],strategy=s['row']['strategy'],profile=p,
            gained_permissions=len(gained),lost_permissions=len(lost),review_slots_with_different_candidate_ID=diverted,
            approvals_in_changed_slots=diverted_approved,operational_decision_differences=operational_differences,
            M0_deny_variant_permit_events=covered_evidence_absence,
            interpretation='Different trajectories; changed-ID counts are descriptive, not a same-input causal review allocation estimate'))
        for sign,rights in [('gained',gained),('lost',lost)]:
            if rights:examples.append(dict(dataset=s['row']['dataset'],seed=s['row']['seed'],strategy=s['row']['strategy'],profile=p,kind=sign,
                permission_examples=sorted(rights)[:20],targets=targets))
    return dict(batch_rows=batch_rows,paired=paired,costs=costs,examples=examples)


def analyze(output,rows,stage,mechanisms):
    expected={(d,s,st,p) for d in DOMAINS for s in sorted({r['seed'] for r in rows}) for st in STRATEGIES for p in PROFILES}
    assert len(rows)==162 and {(r['dataset'],r['seed'],r['strategy'],r['method']) for r in rows}==expected
    normalized=[dict(r,profile=r['method'],_output=str(output)) for r in rows]
    seeds,summary=aggregate(normalized)
    write_csv(output/f'{stage}_summary.csv',summary);write_csv(output/f'{stage}_seed_metrics.csv',seeds)
    write_json(output/f'{stage}_index.json',dict(rows=normalized))
    comparisons(output,normalized,seeds,stage)
    for name,key in [('mechanism_batches','batch_rows'),('paired_mechanisms','paired'),('phase_costs','costs')]:
        write_csv(output/f'{stage}_{name}.csv',[r for m in mechanisms for r in m[key]])
    write_gz(output/f'{stage}_rights_witnesses.json.gz',[r for m in mechanisms for r in m['examples']])
    return decision(output,normalized,summary,seeds,stage)


def timing_analysis(output,rows):
    groups=defaultdict(list)
    for r in rows:groups[r['dataset'],r['seed'],r['method']].append(r['algorithm_seconds'])
    medians={k:statistics.median(v) for k,v in groups.items()};ratios=[]
    for (ds,s,p),v in sorted(medians.items()):
        ratios.append(dict(dataset=ds,seed=s,profile=p,median_algorithm_seconds=v,ratio_vs_M0=v/medians[ds,s,'M0']))
    write_csv(output/'timing_ratios.csv',ratios)


def report(output):
    stages=[s for s in ['dev','pilot'] if (output/f'{s}_decision.json').exists()]
    assert stages
    final=json.loads((output/f'{stages[-1]}_decision.json').read_text());pct=lambda x:'NA' if x in (None,'') else f'{100*float(x):.3f}%'
    lines=['# Pilot Q-search dưới AHP và K10','',
        f'Phép so chính là **M0+Q−M0**. Chặng cuối: **{stages[-1]}**; đủ điều kiện đề xuất xác nhận độc lập: **{final["eligible"]}**. '
        'Q-only là kết quả phụ, không được đổi thành phương án chính.','',
        'Giữ cấu hình Q từ shadow, AHP/warm-up/normalization, triage, review budget và compaction. '
        'Các kết quả sau là recovery pipeline với perfect simulated reviewer, khác oracle ceiling của pool.','']
    for stage in stages:
        d=json.loads((output/f'{stage}_decision.json').read_text());summary=list(csv.DictReader((output/f'{stage}_summary.csv').open()))
        lines += [f'## {stage.capitalize()}','',
            '| Domain | Profile | Permission recovery | Full recovery | RP | RMST H3 | WSC |',
            '|---|---|---:|---:|---:|---:|---:|']
        for r in summary:lines.append(f'| {r["dataset"]} | {r["profile"]} | {pct(r["target_coverage_micro"])} | {pct(r["heldout_recovery_rate"])} | {pct(r["review_precision"])} | {float(r["rmst_h3"]):.3f} | {float(r["final_policy_wsc"]):.3f} |')
        primary=d['profiles']['M0+Q'];lines += ['',f'M0+Q: permission recovery eDocument **{primary["edocument_permission_gain_pp"]:+.3f} pp**, '
            f'dương ở **{primary["positive_seeds"]}/6seed**. Correctness: **{d["correctness_passed"]}**.','',
            f'[Từng seed]({stage}_seed_metrics.csv), [CI]({stage}_paired_confidence_intervals.csv), '
            f'[Mọi regression]({stage}_all_regressions.csv), [Cơ chế theo batch]({stage}_mechanism_batches.csv), '
            f'[Đối chiếu trajectory]({stage}_paired_mechanisms.csv), [Quyền tăng/mất]({stage}_rights_witnesses.json.gz), '
            f'[Chi phí từng khối]({stage}_phase_costs.csv), [Audit độc lập]({stage}_independent_audit.json).','']
    if stages==['dev']:lines += ['## Điểm dừng','',
        'Phép so chính không qua cửa dev nên không dành seed mới, không chạy pilot hoặc timing. '
        'Pool shadow tốt hơn chưa chứng minh chuyển hóa thành recovery dưới AHP/K10 và trajectory thực tế.','']
    else:lines += ['## Kết luận','',
        ('Recovery của phép so chính tăng lặp lại trên seed mới và vượt cửa pilot; đủ căn cứ đề xuất xác nhận độc lập. '
         'Các đánh đổi full/RP/độ trễ/WSC/chi phí phải được xem cùng.' if final['eligible'] else
         'Recovery tăng trên dữ liệu lịch sử nhưng chưa đạt cửa lặp lại trên seed mới. Giữ kết quả phụ và mọi đánh đổi; chưa đủ căn cứ chọn flow chính.'),'']
    if (output/'timing_ratios.csv').exists():lines+=['[Panel timing serial riêng](timing_ratios.csv). Không ghép panel tail này với toàn cohort chất lượng để tuyên bố Pareto runtime.','']
    lines += ['## Ý nghĩa và giới hạn','',
        'Mean strategy trong seed rồi mean sáu seed; pooled approved/reviewed và full/permission counts được báo riêng trong summary. '
        'CI sáu seed là thăm dò. Các mẫu số reviewed rỗng giữ NA. Không gộp dev/pilot hoặc cohort cũ.','',
        'M0 giữ native feature. Q lấy subject/object và event support từ graph khớp chính rule; Q chỉ dùng unique permission trong tìm kiếm. '
        'Q không thay điểm review. Candidate Q trùng Sem/NewAllow với M0 giữ đại diện M0. '
        'Bounds khác nhau giữa profile có thể do pool/warm-up khác nhau; không tuning lại normalization.','',
        'Metric cache tách khỏi thuật toán; reviewer truth cache riêng. Semantic checks bắt buộc vẫn tính trong thuật toán. '
        'Quality có instrumentation/chạy đồng thời nên thời gian của quality không phải benchmark. '
        'RSS ghi tại ranh giới batch; worker high-water là lũy kế process, không phải peak riêng từng ô.','',
        'Các count đổi candidate-ID giữa hai trajectory chỉ mô tả, không chứng minh feedback được chuyển trong một phép so chung đầu vào. '
        'Operational trace không chứa oracle labels; target/truth chỉ ghép ở sidecar đánh giá. '
        'Catalogue cố định, log sinh/phát lại và perfect simulated reviewer; chưa chứng minh cho người review, production logs hoặc entity mới.','',
        '[Protocol dev](dev_protocol.json), [Thiết kế](study_design.json), [Preflight](preflight_audit.json), '
        '[Nguồn/input](input_hashes.json), [Protected inputs](protected_inputs.json), [Manifest](manifest.json).','',
        '**Dừng sau báo cáo. Không thay workflow, mặc định, Word hoặc draw.io.**','']
    (output/'BAO_CAO_PILOT.md').write_text('\n'.join(lines))
    write_json(output/'completion.json',dict(status='completed',stages=stages,main_profile='M0+Q',
        report_sha256=sha_file(output/'BAO_CAO_PILOT.md'),default_changed=False,workflow_adopted=False,
        quality_cells=sum(len(json.loads((output/f'{s}_index.json').read_text())['rows']) for s in stages),
        no_confirmation=True,eligible_for_independent_confirmation=final['eligible']))
