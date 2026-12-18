"""Evaluation-only analysis for the frozen M0 normalization/partition pilot."""
from collections import Counter,defaultdict
from dataclasses import asdict
from pathlib import Path
import csv,gzip,json,statistics
import numpy as np

from completion_analysis import aggregate,audit_operational,evaluation_catalog,rule
from run_revision import write_json,write_csv,sha_file,serial
from src.incremental.policy import SemanticCache
from src.incremental.survival import restricted_mean

PROFILES=['M0','N','P-all','N+P-all']
DOMAINS=['university','workforce','edocument']
METRICS=['heldout_recovery_rate','target_coverage_micro','review_precision','rmst_h3','final_policy_wsc']


def gz(path):
    with gzip.open(path,'rt') as f:return json.load(f)


def write_gz(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    with gzip.GzipFile(filename=str(temp),mode='wb',mtime=0) as f:
        f.write(json.dumps(value,sort_keys=True,default=serial).encode())
    temp.replace(path)


def reference(experiment):
    return dict(users=experiment.scenario.users,objects=experiment.scenario.objects,
        initial_policy=[asdict(r) for r in experiment.scenario.initial_policy()],
        ground_truth=[[asdict(r) for r in experiment.scenario.ground_truth_rules(b)] for b in range(8)],
        targets=[dict(target_id=t['target_id'],activation=t['injection_batch'],delta=sorted(t['semantics']))
                 for t in experiment.holdout_targets])


def normalize_row(output,row):
    folder=output/row['folder'];a=audit_operational(output,row)
    targets=list(csv.DictReader((folder/'targets.csv').open()))
    assert all(int(t['followup'])>=3 for t in targets)
    return dict(row,profile=row['method'],_output=str(output),
        review_precision=row['total_approved']/row['total_reviewed'] if row['total_reviewed'] else None,
        rmst_h3=restricted_mean([dict(duration=int(t['duration']),event=int(t['event'])) for t in targets],3) if targets else None)


def clipping(output,rows):
    streams=[]
    for row in rows:
        events=gz(output/row['folder']/'ranking_trace.json.gz')
        counts=defaultdict(Counter)
        for event in events:
            if event['stage']!='initial' or event['batch']<2:continue
            bounds=event['normalization']['normalization_bounds']
            if not bounds:continue
            names=['coverage','reliability','support','stability','diversity']
            for c in event['candidates']:
                for k,(low,high) in zip(names,bounds):
                    v=c['raw'][k];d=counts[k];d['observations']+=1
                    d['below_min']+=v<low-1e-12;d['above_max']+=v>high+1e-12
                    d['constant_bound_varied']+=(low==high and abs(v-low)>1e-12)
                    d['normalized_zero']+=abs(c['normalized'][k])<1e-12
        for feature,d in counts.items():
            streams.append(dict(dataset=row['dataset'],seed=row['seed'],strategy=row['strategy'],profile=row['profile'],
                feature=feature,**dict(d),clipped_fraction=(d['below_min']+d['above_max'])/d['observations']))
    write_csv(output/'normalization_stream_metrics.csv',streams)
    groups=defaultdict(list)
    for r in streams:groups[r['dataset'],r['seed'],r['profile'],r['feature']].append(r['clipped_fraction'])
    seeds=[dict(dataset=ds,seed=s,profile=p,feature=f,clipped_fraction=statistics.mean(v)) for (ds,s,p,f),v in groups.items()]
    write_csv(output/'normalization_seed_metrics.csv',seeds)
    groups=defaultdict(list)
    for r in seeds:groups[r['dataset'],r['profile'],r['feature']].append(r['clipped_fraction'])
    summary=[dict(dataset=ds,profile=p,feature=f,mean_clipped_fraction=statistics.mean(v)) for (ds,p,f),v in sorted(groups.items())]
    write_csv(output/'normalization_summary.csv',summary)
    return summary


def comparisons(output,rows,seeds):
    paired=[];losses=[]
    lookup={(r['dataset'],r['seed'],r['strategy'],r['profile']):r for r in rows}
    contrasts=[('N','M0'),('P-all','M0'),('N+P-all','M0'),('N+P-all','P-all'),('N+P-all','N')]
    for ds in DOMAINS:
        for profile,against in contrasts:
            for metric in METRICS:
                a={r['seed']:r[metric] for r in seeds if r['dataset']==ds and r['profile']==profile}
                b={r['seed']:r[metric] for r in seeds if r['dataset']==ds and r['profile']==against}
                delta=[a[s]-b[s] for s in sorted(a) if a[s] is not None and b[s] is not None]
                if not delta:continue
                rng=np.random.default_rng(42);arr=np.array(delta)
                boot=arr[rng.integers(0,len(arr),size=(10000,len(arr)))].mean(axis=1)
                paired.append(dict(dataset=ds,profile=profile,against=against,metric=metric,delta=float(arr.mean()),
                    ci_low=float(np.quantile(boot,.025)),ci_high=float(np.quantile(boot,.975)),
                    positive=sum(x>1e-12 for x in delta),negative=sum(x<-1e-12 for x in delta),ties=sum(abs(x)<=1e-12 for x in delta),
                    seeds=len(delta),inference='Exploratory paired seed percentile bootstrap,10000 samples,RNG42; not simultaneous/confirmation'))
                for s in sorted(a):
                    for st in ['tail','diverse','random']:
                        av=lookup[ds,s,st,profile][metric];bv=lookup[ds,s,st,against][metric]
                        if av is None or bv is None:continue
                        d=av-bv
                        losses.append(dict(dataset=ds,seed=s,strategy=st,profile=profile,against=against,metric=metric,delta=d,
                            adverse=d>1e-12 if metric in {'rmst_h3','final_policy_wsc'} else d<-1e-12))
    write_csv(output/'paired_confidence_intervals.csv',paired)
    write_csv(output/'all_regressions.csv',losses)
    return paired


def decision(output,summary,seeds):
    by={(r['dataset'],r['profile']):r for r in summary};decisions=[]
    def nondecreasing(a,b):return a is not None and b is not None and a>=b-1e-12
    for p in PROFILES[1:]:
        gain=by['edocument',p]['target_coverage_micro']-by['edocument','M0']['target_coverage_micro']
        a={r['seed']:r['target_coverage_micro'] for r in seeds if r['dataset']=='edocument' and r['profile']==p}
        b={r['seed']:r['target_coverage_micro'] for r in seeds if r['dataset']=='edocument' and r['profile']=='M0'}
        positive=sum(a[s] is not None and b[s] is not None and a[s]>b[s]+1e-12 for s in a)
        guards={}
        for ds in DOMAINS:
            guards[ds]=dict(full=nondecreasing(by[ds,p]['heldout_recovery_rate'],by[ds,'M0']['heldout_recovery_rate']),
                permission=nondecreasing(by[ds,p]['target_coverage_micro'],by[ds,'M0']['target_coverage_micro']),
                RP=nondecreasing(by[ds,p]['review_precision'],by[ds,'M0']['review_precision']),
                RMST=nondecreasing(by[ds,'M0']['rmst_h3'],by[ds,p]['rmst_h3']))
        eligible=gain>=.01-1e-12 and positive>=4 and all(all(v.values()) for v in guards.values())
        decisions.append(dict(profile=p,edocument_permission_gain_pp=100*gain,positive_edocument_seeds=positive,
            guards=guards,eligible=eligible,defaults_changed=False))
    names=[d['profile'] for d in decisions if d['eligible']]
    priority={p:i for i,p in enumerate(PROFILES)}
    def key(p):
        rp=statistics.mean(by[ds,p]['review_precision'] for ds in DOMAINS)
        return (-by['edocument',p]['target_coverage_micro'],-by['edocument',p]['heldout_recovery_rate'],-rp,priority[p])
    chosen=min(names,key=key) if names else None
    result=dict(status='pilot_complete',decisions=decisions,selected_for_timing=chosen,
        defaults_changed=False,workflow_changed=False,validation_run=False,confirmation_run=False)
    write_json(output/'default_decision.json',result);return result


def mechanism_evidence(output,rows):
    """Join validity after mining; compare candidates only where their IDs match."""
    lookup={(r['dataset'],r['seed'],r['strategy'],r['profile']):r for r in rows}
    rank_changes=[];review_changes=[];rights=[];target_changes=[]
    for (ds,seed,st,p),row in sorted(lookup.items()):
        if p=='M0':continue
        base=lookup[ds,seed,st,'M0'];folder=output/row['folder'];bfolder=output/base['folder']
        frames=gz(folder/'operational_trace.json.gz');bframes=gz(bfolder/'operational_trace.json.gz')
        ref=gz(folder/'evaluation_reference.json.gz');users,objects=evaluation_catalog(ref)
        cache=SemanticCache();policies=json.loads((folder/'batch_policies.json').read_text());bp=json.loads((bfolder/'batch_policies.json').read_text())
        sem=lambda rules:cache.policy([rule(x) for x in rules],users,objects)
        for batch,(f,bf) in enumerate(zip(frames,bframes)):
            current=sem(ref['initial_policy'] if batch==0 else policies[batch-1]);bcurrent=sem(ref['initial_policy'] if batch==0 else bp[batch-1])
            truth=sem(ref['ground_truth'][batch])
            a={c['candidate_id']:(i+1,c) for i,c in enumerate(f['candidates'])};b={c['candidate_id']:(i+1,c) for i,c in enumerate(bf['candidates'])}
            same_pool=a.keys()==b.keys();same_policy=current==bcurrent
            for identity in a.keys()&b.keys():
                ar,c=a[identity];br,_=b[identity]
                if ar==br:continue
                new=cache.rule(rule(c['rule']),users,objects)-current
                rank_changes.append(dict(dataset=ds,seed=seed,strategy=st,profile=p,batch=batch,candidate_id=identity,
                    M0_rank=br,new_rank=ar,valid_at_this_batch=bool(new and new<=truth),
                    same_candidate_pool=same_pool,same_policy_before_review=same_policy,
                    interpretation='Matched observational comparison; causal only under identical inputs'))
            for identity in sorted(set(f['review_order'])|set(bf['review_order'])):
                av=f['outcomes'].get(identity);bv=bf['outcomes'].get(identity)
                aq=identity in f['review_order'];bq=identity in bf['review_order']
                if aq==bq and av==bv:continue
                review_changes.append(dict(dataset=ds,seed=seed,strategy=st,profile=p,batch=batch,candidate_id=identity,
                    M0_reviewed=bq,profile_reviewed=aq,M0_outcome=bv,profile_outcome=av,same_pool=same_pool,same_policy=same_policy))
        final=sem(policies[-1]);bfinal=sem(bp[-1])
        delta=set().union(*({tuple(x) for x in t['delta']} for t in ref['targets'])) if ref['targets'] else set()
        gained=(final-bfinal)&delta;lost=(bfinal-final)&delta
        rights.append(dict(dataset=ds,seed=seed,strategy=st,profile=p,
            gained_target_permissions=sorted(gained),lost_target_permissions=sorted(lost)))
        targets={t['target_id']:t for t in csv.DictReader((folder/'targets.csv').open())}
        btargets={t['target_id']:t for t in csv.DictReader((bfolder/'targets.csv').open())}
        assert targets.keys()==btargets.keys()
        for identity,t in targets.items():
            bt=btargets[identity]
            target_changes.append(dict(dataset=ds,seed=seed,strategy=st,profile=p,target_id=identity,
                M0_full=int(bt['event']),profile_full=int(t['event']),M0_partial=float(bt['partial_recovery']),profile_partial=float(t['partial_recovery']),
                M0_duration=int(bt['duration']),profile_duration=int(t['duration']),followup=int(t['followup'])))
    write_csv(output/'candidate_rank_changes.csv',rank_changes)
    write_csv(output/'review_changes.csv',review_changes)
    write_csv(output/'target_changes.csv',target_changes)
    write_gz(output/'permission_changes.json.gz',rights)
    summary=[]
    for ds in DOMAINS:
        for p in PROFILES[1:]:
            selected=[r for r in rights if r['dataset']==ds and r['profile']==p]
            summary.append(dict(dataset=ds,profile=p,
                gained_right_occurrences=sum(len(x['gained_target_permissions']) for x in selected),
                lost_right_occurrences=sum(len(x['lost_target_permissions']) for x in selected)))
    write_csv(output/'permission_change_summary.csv',summary)
    return dict(rank_changes=len(rank_changes),review_changes=len(review_changes),permission_changes=summary,
                caveat='Permission counts are deduplicated within stream, not independent business rights across streams; rank comparisons after policy divergence are not causal.')


def analyze(output,rows):
    normalized=[normalize_row(output,r) for r in rows]
    seeds,summary=aggregate(normalized)
    write_json(output/'pilot_index.json',dict(rows=normalized))
    write_csv(output/'pilot_seed_metrics.csv',seeds);write_csv(output/'pilot_summary.csv',summary)
    comparisons(output,normalized,seeds)
    clipping(output,normalized)
    d=decision(output,summary,seeds)
    evidence=mechanism_evidence(output,normalized)
    write_json(output/'mechanism_analysis.json',evidence)
    phases=[]
    for r in normalized:
        batches=list(csv.DictReader((output/r['folder']/'batch_metrics.csv').open()))
        phases.append(dict(dataset=r['dataset'],seed=r['seed'],strategy=r['strategy'],profile=r['profile'],
            **{k:sum(float(b[k]) for b in batches) for k in ['preparation_seconds','triage_seconds','mining_seconds','scoring_seconds','review_seconds','compaction_seconds','evaluation_seconds','diagnostic_seconds']},
            observation_seconds=r.get('observation_seconds',0),
            caveat='Instrumented concurrent quality run; no comparative runtime inference'))
    write_csv(output/'phase_costs.csv',phases)
    return d


def timing_analysis(output,rows):
    groups=defaultdict(list)
    for r in rows:groups[r['dataset'],r['seed'],r['method']].append(r['wall_seconds'])
    medians=[dict(dataset=ds,seed=s,profile=p,median_seconds=statistics.median(v),repeats=len(v)) for (ds,s,p),v in sorted(groups.items())]
    write_csv(output/'timing_seed_medians.csv',medians)
    chosen=json.loads((output/'default_decision.json').read_text())['selected_for_timing'];ratios=[]
    for ds in DOMAINS:
        values=[statistics.median(v)/statistics.median(groups[ds,s,'M0']) for (d,s,p),v in groups.items() if d==ds and p==chosen]
        arr=np.log(values);rng=np.random.default_rng(42)
        boot=np.exp(arr[rng.integers(0,len(arr),size=(10000,len(arr)))].mean(axis=1))
        ratios.append(dict(dataset=ds,profile=chosen,ratio=float(np.exp(arr.mean())),ci_low=float(np.quantile(boot,.025)),ci_high=float(np.quantile(boot,.975)),seeds=len(values)))
    write_csv(output/'timing_ratios.csv',ratios)


def report(output):
    read=lambda name:list(csv.DictReader((output/name).open()))
    summary=read('pilot_summary.csv');clipping_rows=read('normalization_summary.csv')
    decision=json.loads((output/'default_decision.json').read_text())
    lines=['# Pilot cải thiện recovery trong workflow M0','',
        '**Kết luận:** '+('Có cấu hình đủ điều kiện đề xuất xác nhận độc lập.' if decision['selected_for_timing'] else 'Chưa có cấu hình đạt toàn bộ điều kiện đã khóa; giữ M0.'),
        '','Workflow, ma trận AHP, triage, graph/miner và K=10 giữ nguyên. Không chạy validation/confirmation; không đổi mặc định.','',
        '## Chất lượng trên sáu seed mới','',
        '| Domain | Profile | Full | Permission | RP | Approved/reviewed | RMST H=3 | WSC |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in summary:
        fmt=lambda k:'NA' if r[k] in ('',None) else f'{100*float(r[k]):.3f}%'
        scalar=lambda k:'NA' if r[k] in ('',None) else f'{float(r[k]):.3f}'
        lines.append(f"| {r['dataset']} | {r['profile']} | {fmt('heldout_recovery_rate')} | {fmt('target_coverage_micro')} | {fmt('review_precision')} | {r['pooled_approved']}/{r['pooled_reviewed']} | {scalar('rmst_h3')} | {scalar('final_policy_wsc')} |")
    lines+=['','Tỷ lệ là mean strategy trong seed rồi mean sáu seed; counts pooled báo riêng. CI ghép cặp chỉ thăm dò, không chứng minh dominance hay tính tổng quát.','',
        '## Chuẩn hóa và clipping','',
        '| Domain | Profile | Mean tỷ lệ coverage ngoài bounds sau warm-up |','|---|---|---:|']
    for r in clipping_rows:
        if r['feature']=='coverage':lines.append(f"| {r['dataset']} | {r['profile']} | {100*float(r['mean_clipped_fraction']):.3f}% |")
    lines+=['','Đây là clipping ở lần xếp hạng đầu batch, so với bounds thật được log. Cột hằng và normalized=0 có bảng riêng; giá trị0 không tự động đồng nghĩa lỗi. N giữ bounds trong batch sau warm-up; trước warm-up giữ hành vi per-call vốn có của engine.','',
        '## Cửa chất lượng','',
        '| Profile | Δ permission eDocument (pp) | Seed tăng | Pass tất cả guard | Đủ điều kiện |',
        '|---|---:|---:|---|---|']
    for d in decision['decisions']:
        lines.append(f"| {d['profile']} | {d['edocument_permission_gain_pp']:.3f} | {d['positive_edocument_seeds']}/6 | {all(all(g.values()) for g in d['guards'].values())} | {d['eligible']} |")
    lines+=['','Yêu cầu: permission eDocument tăng≥1pp, dương≥4/6 seed; full/permission/RP không giảm và RMST không tăng theo mean ở từng domain. Chi tiết từng guard ở [default_decision.json](default_decision.json).',
        '', '## Candidate, review và quyền phục hồi','',
        '- [Candidate đúng lên/xuống hạng](candidate_rank_changes.csv), [thay đổi review](review_changes.csv).',
        '- [Target phục hồi hoặc bị bỏ lỡ](target_changes.csv), [quyền tăng/mất từng stream](permission_changes.json.gz), [tổng hợp counts](permission_change_summary.csv).',
        '- N/M0 và N+P-all/P-all có cùng Sem pool trên đầu vào chung đã kiểm tra ở preflight. Khi policy trong chạy end-to-end đã khác, đổi hạng là quan sát theo trajectory, không coi là tác động nhân quả cô lập của normalization.',
        '', '## Chi phí và kiểm chứng','']
    if (output/'timing_index.json').exists():
        lines+=['Có panel timing serial riêng trên ba seed đầu, tail:18 warm-up và126 phép đo; [ratios](timing_ratios.csv). Không ghép panel này thành Pareto runtime của toàn cohort chất lượng.']
    else:lines+=['Không có profile qua cửa chất lượng nên không chạy timing serial. Wall time/phase costs của quality có instrumentation và chạy đồng thời không dùng để tuyên bố speedup.']
    lines+=['','- [Protocol khóa trước log mới](pilot_protocol.json), [seed registry](seed_registry.json), [ledger chuyển seed](seed_transfer.json).',
        '- [Hồi quy54 ô](regression_audit.json), [local/global36 cặp](local_global_verification.json), [pool Sem invariance](common_input_verification.json), [tests](unit_tests.log).',
        '- [Mọi regression](all_regressions.csv), [paired CI](paired_confidence_intervals.csv), [phase costs](phase_costs.csv).',
        '', 'Ba catalogue cố định, log sinh/phát lại và perfect simulated reviewer. Không kết luận cho production logs/entity mới. Không chọn lại tham số, seed hoặc domain theo kết quả pilot.']
    (output/'BAO_CAO_PILOT.md').write_text('\n'.join(lines)+'\n')
