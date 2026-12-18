"""Post-run metrics and fixed primary comparison; never used by discovery."""
from collections import defaultdict,Counter
from pathlib import Path
import csv,gzip,json,statistics,time
import numpy as np
from completion_analysis import aggregate,audit_operational,evaluation_catalog,rule,METRICS
from evidence_core_analysis import normalize_row,reference,write_gz
from run_revision import write_csv,write_json,sha_file
from src.incremental.policy import SemanticCache

PROFILES=['M0','U','V']
DOMAINS=['university','workforce','edocument']
STRATEGIES=['tail','diverse','random']


def gz(p):
    with gzip.open(p,'rt') as f:return json.load(f)


def comparisons(output,rows,seeds,stage):
    intervals=[];regressions=[]
    lookup={(r['dataset'],r['seed'],r['strategy'],r['profile']):r for r in rows}
    for ds in DOMAINS:
        for p,control_profile in [('V','U'),('V','M0'),('U','M0')]:
            for metric in METRICS:
                control={r['seed']:r.get(metric) for r in seeds if r['dataset']==ds and r['profile']==control_profile}
                variant={r['seed']:r.get(metric) for r in seeds if r['dataset']==ds and r['profile']==p}
                ids=sorted(control);assert ids==sorted(variant) and len(ids)==6
                item=dict(dataset=ds,profile=p,against=control_profile,metric=metric,primary=p=='V' and control_profile=='U')
                if any(control[s] is None or variant[s] is None for s in ids):
                    item.update(mean=None,ci_low=None,ci_high=None,status='NA seed retained; no silent omission')
                else:
                    a=np.asarray([variant[s]-control[s] for s in ids]);rng=np.random.default_rng(42)
                    draws=a[rng.integers(0,6,size=(10000,6))].mean(axis=1)
                    item.update(mean=float(a.mean()),ci_low=float(np.quantile(draws,.025)),ci_high=float(np.quantile(draws,.975)),
                        positive=int(sum(a>1e-12)),negative=int(sum(a< -1e-12)),ties=int(sum(abs(a)<=1e-12)),
                        status='Exploratory paired seed percentile bootstrap;10000;RNG42')
                intervals.append(item)
                for s in ids:
                    for st in STRATEGIES:
                        a=lookup[ds,s,st,p].get(metric);b=lookup[ds,s,st,control_profile].get(metric)
                        if a is None or b is None:continue
                        adverse=(a>b+1e-12) if metric in ['rmst_h3','final_policy_wsc'] else (a<b-1e-12) if metric in ['review_precision','heldout_recovery_rate','target_coverage_macro','target_coverage_micro'] else False
                        if adverse:regressions.append(dict(dataset=ds,seed=s,strategy=st,profile=p,against=control_profile,metric=metric,control=b,variant=a,delta=a-b))
    write_csv(output/f'{stage}_paired_confidence_intervals.csv',intervals)
    write_csv(output/f'{stage}_all_regressions.csv',regressions)


def decision(output,rows,summary,seeds,stage):
    by={(r['dataset'],r['profile']):r for r in summary}
    audit=json.loads((output/f'{stage}_independent_audit.json').read_text())
    correct=len(rows)==162 and audit['status']=='passed' and all(r['status']=='completed' and r['correctness_passed'] for r in rows)
    gain=by['edocument','V']['target_coverage_micro']-by['edocument','M0']['target_coverage_micro']
    variants={r['seed']:r['target_coverage_micro'] for r in seeds if r['dataset']=='edocument' and r['profile']=='V'}
    controls={r['seed']:r['target_coverage_micro'] for r in seeds if r['dataset']=='edocument' and r['profile']=='M0'}
    positive=sum(variants[s]>controls[s]+1e-12 for s in controls)
    wf=by['workforce','V']['target_coverage_micro']-by['workforce','M0']['target_coverage_micro']
    uni=all(abs(by['university','V'][k]-1.)<1e-12 for k in ['target_coverage_micro','heldout_recovery_rate'])
    gain_u=by['edocument','V']['target_coverage_micro']-by['edocument','U']['target_coverage_micro']
    guard=correct and wf>=-.01-1e-12 and uni and gain_u>1e-12
    dev=guard and gain>1e-12 and positive>=2;pilot=guard and gain>=.01-1e-12 and positive>=4
    result=dict(stage=stage,status='completed',main_profile='V',primary_against='U',reference='M0',
        correctness_passed=correct,edocument_permission_gain_vs_U_pp=100*gain_u,edocument_permission_gain_pp=100*gain,positive_edocument_seeds=positive,
        workforce_permission_delta_pp=100*wf,workforce_guard=wf>=-.01-1e-12,university_guard=uni,
        dev_gate=dev,pilot_gate=pilot,proceed=stage=='dev' and dev,eligible=stage=='pilot' and pilot,
        tradeoffs={control:{ds:{k:(by[ds,'V'][k]-by[ds,control][k] if by[ds,'V'].get(k) is not None and by[ds,control].get(k) is not None else None) for k in METRICS} for ds in DOMAINS} for control in ['M0','U']},
        default_changed=False,workflow_adopted=False,confirmation_run=False,no_profile_or_ratio_reselection=True)
    write_json(output/f'{stage}_decision.json',result);return result


def mechanism_case(task):
    root,group,stage=task;out=Path(root);streams={};costs=[];batch_rows=[];examples=[];allocation=[]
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
            decisions={x['candidate_id']:x for x in f.get('review_selection',[])}
            for position,identity in enumerate(f['review_order'],1):
                choice=decisions.get(identity,{})
                allocation.append(dict(dataset=row['dataset'],seed=row['seed'],strategy=row['strategy'],profile=row['method'],batch=b,
                    feedback_position=position,candidate_id=identity,actual_source=origins.get(identity,'M0'),
                    requested_source=choice.get('requested_source','global_AHP'),borrowed=choice.get('borrowed',False),
                    borrow_reason=choice.get('borrow_reason'),AHP_rank=choice.get('AHP_rank'),outcome=f['outcomes'][identity]))
            before=after
        account=json.loads((folder/'scope_accounting.json').read_text());costs.append(dict(dataset=row['dataset'],seed=row['seed'],strategy=row['strategy'],profile=row['method'],
            **account['phase_totals'],offline_audit_seconds=json.loads((folder/'offline_diagnostic.json').read_text())['offline_verification_seconds'],
            worker_cumulative_peak_rss_kib=account['worker_cumulative_peak_rss_kib']))
        streams[row['method']]=stream
    paired=[]
    for p,control in [('U','M0'),('V','M0'),('V','U')]:
        m0=streams[control]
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
        paired.append(dict(dataset=s['row']['dataset'],seed=s['row']['seed'],strategy=s['row']['strategy'],profile=p,against=control,
            gained_permissions=len(gained),lost_permissions=len(lost),review_slots_with_different_candidate_ID=diverted,
            approvals_in_changed_slots=diverted_approved,operational_decision_differences=operational_differences,
            M0_deny_variant_permit_events=covered_evidence_absence,
            interpretation='Different trajectories; changed-ID counts are descriptive, not a same-input causal review allocation estimate'))
        for sign,rights in [('gained',gained),('lost',lost)]:
            if rights:examples.append(dict(dataset=s['row']['dataset'],seed=s['row']['seed'],strategy=s['row']['strategy'],profile=p,against=control,kind=sign,
                permission_examples=sorted(rights)[:20],targets=targets))
    return dict(batch_rows=batch_rows,paired=paired,costs=costs,examples=examples,allocation=allocation)


def analyze(output,rows,stage,mechanisms):
    expected={(d,s,st,p) for d in DOMAINS for s in sorted({r['seed'] for r in rows}) for st in STRATEGIES for p in PROFILES}
    assert len(rows)==162 and {(r['dataset'],r['seed'],r['strategy'],r['method']) for r in rows}==expected
    normalized=[dict(r,profile=r['method'],_output=str(output)) for r in rows]
    seeds,summary=aggregate(normalized)
    write_csv(output/f'{stage}_summary.csv',summary);write_csv(output/f'{stage}_seed_metrics.csv',seeds)
    write_json(output/f'{stage}_index.json',dict(rows=normalized))
    comparisons(output,normalized,seeds,stage)
    for name,key in [('mechanism_batches','batch_rows'),('paired_mechanisms','paired'),('phase_costs','costs'),('source_allocation','allocation')]:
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
    stages=[s for s in ['dev','pilot'] if (output/f'{s}_decision.json').exists()];assert stages
    final=json.loads((output/f'{stages[-1]}_decision.json').read_text());pct=lambda x:'NA' if x in (None,'') else f'{100*float(x):.3f}%'
    lines=['# Q-review động trong toàn pipeline','',
        'Phép so chính **V−U** kiểm tra selector Q động; M0 là mốc đánh giá recovery/regression. '
        'V chọn Q giảm dần rồi AHP, canonical và ID ở từng lượt feedback; d=0 nhận Q=0. '
        'Giữ nguyên bộ sinh, feature, AHP toàn pool, bounds/warm-up và K10; giữ công thức Q đã khóa.','']
    for stage in stages:
        d=json.loads((output/f'{stage}_decision.json').read_text());summary=list(csv.DictReader((output/f'{stage}_summary.csv').open()))
        lines += [f'## {stage.capitalize()}','',
            '| Domain | Profile | Permission recovery | Full recovery | RP | RMST H3 | WSC |',
            '|---|---|---:|---:|---:|---:|---:|']
        for r in summary:lines.append(f'| {r["dataset"]} | {r["profile"]} | {pct(r["target_coverage_micro"])} | {pct(r["heldout_recovery_rate"])} | {pct(r["review_precision"])} | {float(r["rmst_h3"]):.3f} | {float(r["final_policy_wsc"]):.3f} |')
        lines += ['',f'V−M0: permission eDocument **{d["edocument_permission_gain_pp"]:+.3f} pp**, dương **{d["positive_edocument_seeds"]}/6 seed**; '
            f'Workforce **{d["workforce_permission_delta_pp"]:+.3f} pp**, guard tối đa −1 pp: **{d["workforce_guard"]}**. '
            f'V−U eDocument **{d["edocument_permission_gain_vs_U_pp"]:+.3f} pp**. University bảo toàn: **{d["university_guard"]}**. Correctness: **{d["correctness_passed"]}**.','',
            f'[Từng seed]({stage}_seed_metrics.csv), [CI V−U/V−M0/U−M0]({stage}_paired_confidence_intervals.csv), '
            f'[Mọi regression]({stage}_all_regressions.csv), [Phân bổ feedback]({stage}_source_allocation.csv), '
            f'[Cơ chế theo batch]({stage}_mechanism_batches.csv), [Trajectory]({stage}_paired_mechanisms.csv), '
            f'[Quyền/target tăng mất]({stage}_rights_witnesses.json.gz), [Chi phí từng khối]({stage}_phase_costs.csv), '
            f'[Audit độc lập]({stage}_independent_audit.json).','']
    lines+=['## Kết luận và điểm dừng','']
    if stages==['dev']:
        lines+=['V không đạt cửa dev; dừng trước khi dành seed mới hoặc sinh log mới. Không chạy pilot, timing hoặc confirmation. '
            'Top 10 shadow tốt hơn hoặc tăng RP riêng lẻ không bảo đảm tăng recovery cuối stream.','']
    elif final['eligible']:
        lines+=['V đạt cửa pilot đã khóa, đủ căn cứ đề xuất xác nhận độc lập; các đánh đổi vẫn phải được xem đầy đủ.','']
    else:lines+=['Dev đạt nhưng pilot mới không đạt toàn bộ cửa chất lượng; giữ mọi regression và chưa đề xuất chọn flow chính.','']
    if (output/'timing_ratios.csv').exists():lines+=['[Panel timing serial riêng](timing_ratios.csv); không ghép với toàn cohort chất lượng thành Pareto runtime.','']
    lines+=['## Hạch toán và giới hạn','',
        'Mean strategy trong seed rồi mean sáu seed; pooled ratios riêng trong summary. CI bootstrap ghép cặp 10.000 lần RNG42 chỉ thăm dò. '
        'Hai holdout là số yêu cầu, không chọn lại target semantic delta rỗng. Mọi ô lỗi/thiếu được giữ và chặn cửa correctness.','',
        'Nguồn Q trùng canonical/NewAllow giữ đại diện M0; redundant/risk skip không tiêu feedback. '
        'Native refresh và AHP rerank chạy trước mỗi lựa chọn; Q dùng số đếm nguyên NewAllow/demand mới nhất.','',
        'Pool/feature/bounds chung đầu vào được kiểm tra riêng. Khi approval làm policy và evidence phân kỳ, '
        'so sánh trajectory không phải phép so pool chung đầu vào hoặc chứng minh nhân quả riêng của một feature.','',
        'Cache thuật toán, metric và simulated-reviewer truth tách riêng. Chi phí bộ chọn nằm trong review block, không cộng lần hai. '
        'Quality có trace/chạy đồng thời không dùng kết luận speedup. RSS tại ranh giới batch; worker highwater là lũy kế process. '
        'Timing tắt diagnostic exports nhưng Q nguyên bản vẫn dựng trace nội bộ.','',
        'Catalogue cố định, log sinh/phát lại và perfect simulated reviewer; chưa chứng minh với reviewer người hoặc production logs.','',
        '[Protocol dev](dev_protocol.json), [Thiết kế](study_design.json), [Preflight](preflight_audit.json), '
        '[Replay M0/U lịch sử](historical_m0_audit.json), [Nguồn/input](input_hashes.json), [Manifest](manifest.json).','',
        '**Dừng sau báo cáo. Không thay workflow, mặc định, Word hoặc draw.io.**','']
    (output/'BAO_CAO_PILOT.md').write_text('\n'.join(lines))
    write_json(output/'completion.json',dict(status='completed',stages=stages,main_profile='V',primary_against='U',
        report_sha256=sha_file(output/'BAO_CAO_PILOT.md'),default_changed=False,workflow_adopted=False,
        quality_cells=sum(len(json.loads((output/f'{s}_index.json').read_text())['rows']) for s in stages),
        no_confirmation=True,eligible_for_independent_confirmation=final['eligible']))
