"""Predeclared follow-up ablations, old-control reuse and fresh confirmation."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone
import argparse
import hashlib
import json
from pathlib import Path
import random
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments import evaluate_json_balanced as old
from src.incremental.json_mining import read_document, write_json
from src.research.json_followup import FollowupExperiment, PROFILES, followup_config

DEV=[42,7,11,23,47,101]
FRESH=list(range(23001,23011))
CONTROLS=['p0','baseline','evidence-v2','evidence-v3-g','evidence-v3-rq5g','evidence-v3-r']
OLD=ROOT/'outputs/json_balanced_20261024'


def hashes():
    paths=[*sorted((ROOT/'src/incremental').glob('*.py')),Path(__file__),
           ROOT/'src/research/json_followup.py',ROOT/'experiments/evaluate_json_balanced.py']
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def run_task(task):
    old.JsonIncrementalExperiment=FollowupExperiment
    old.pipeline_for_profile=followup_config
    return old.run_seed(task)


def pooled(rows):
    def ratio(n,d):
        denominator=sum(r[d] for r in rows)
        return sum(r[n] for r in rows)/denominator if denominator else None
    return dict(review_precision=ratio('approved','reviewed'),recovery_rate=ratio('recovered','targets'),
        permission_recovery_rate=ratio('recovered_permissions','target_permissions'),
        reviewed=sum(r['reviewed'] for r in rows),approved=sum(r['approved'] for r in rows),
        targets=sum(r['targets'] for r in rows),recovered=sum(r['recovered'] for r in rows),
        recovered_permissions=sum(r['recovered_permissions'] for r in rows),
        target_permissions=sum(r['target_permissions'] for r in rows),
        rmst=sum(r['rmst'] for r in rows)/len(rows),
        wsc=sum(r['final_wsc'] for r in rows))


def selection(rows):
    stats=old.macro(rows);base=stats['evidence-v2']
    candidates=[p for p in stats if p not in ['p0','baseline','evidence-v2']
                and stats[p]['permission_recovery_rate']>=base['permission_recovery_rate']]
    def dominates(a,b):
        return all(stats[a][k]>=stats[b][k] for k in ['review_precision','recovery_rate']) and any(
            stats[a][k]>stats[b][k] for k in ['review_precision','recovery_rate'])
    pareto=[p for p in candidates if not any(dominates(q,p) for q in candidates if p!=q)]
    if not pareto: return dict(selected=[],pareto=[],macro=stats)
    tie=lambda p:(stats[p]['rmst'],stats[p]['final_wsc'],p)
    representatives={
        'precision':min(pareto,key=lambda p:(-stats[p]['review_precision'],*tie(p))),
        'recovery':min(pareto,key=lambda p:(-stats[p]['recovery_rate'],*tie(p))),
        'balanced':min(pareto,key=lambda p:((1-stats[p]['review_precision'])**2+
                                          (1-stats[p]['recovery_rate'])**2,*tie(p)))}
    return dict(selected=list(dict.fromkeys(representatives.values())),pareto=pareto,
                representatives=representatives,macro=stats)


def report(root,dev,confirmation,frozen):
    stats={p:pooled([r for r in confirmation if r['profile']==p]) for p in sorted({r['profile'] for r in confirmation})}
    macro=old.macro(confirmation);base=macro['evidence-v2'];pooled_base=stats['evidence-v2']
    eligibility={p:all(macro[p][k]>=base[k] and stats[p][k]>=pooled_base[k] for k in
        ['review_precision','recovery_rate','permission_recovery_rate']) and any(macro[p][k]>base[k] for k in
        ['review_precision','recovery_rate','permission_recovery_rate']) for p in frozen['selected']}
    paired=[];rng=random.Random(20261024)
    for p in frozen['selected']:
        differences={k:[] for k in ['review_precision','recovery_rate','permission_recovery_rate','rmst']}
        for seed in FRESH:
            a=next(r for r in confirmation if r['seed']==seed and r['profile']=='evidence-v2')
            b=next(r for r in confirmation if r['seed']==seed and r['profile']==p)
            for k in differences: differences[k].append((b[k] or 0)-(a[k] or 0))
        for metric,values in differences.items():
            samples=sorted(sum(rng.choices(values,k=len(values)))/len(values) for _ in range(10000))
            paired.append(dict(profile=p,metric=metric,macro_delta=sum(values)/len(values),
                               paired_seed_bootstrap_95=[samples[250],samples[9749]],seed_deltas=values))
    write_json(root/'summary.json',dict(development=old.macro(dev),confirmation_macro=macro,
        confirmation_pooled=stats,promotion_eligible=eligibility,paired_intervals=paired,
        default_changed=False,note='No automatic default change; bootstrap is conditional on this fixed catalogue.'))
    lines=['# Vòng ablation và xác nhận tiếp theo','',
        'Cấu hình khóa trước khi mở mười seed mới 23001–23010. Các seed đã xem chỉ dùng phát triển/chẩn đoán.',
        '', '| Profile | Precision | Target đủ | Quyền phục hồi | Review | RMST H=5 |',
        '|---|---:|---:|---:|---:|---:|']
    for p,s in stats.items():
        precision='—' if s['review_precision'] is None else f"{s['review_precision']:.2%}"
        lines.append(f"| {p} | {precision} | {s['recovered']}/{s['targets']} | {s['permission_recovery_rate']:.2%} | {s['reviewed']} | {s['rmst']:.3f} |")
    lines.extend(['','Điều kiện cân nhắc thay mặc định (macro và pooled): `'+json.dumps(eligibility)+'`.',
        'Không tự thay mặc định sau nghiên cứu. Xem summary.json để biết khoảng bootstrap ghép cặp theo seed và mọi seed suy giảm.',
        'Đây là xác nhận trên một catalogue mô phỏng, không phải xác nhận nghiệp vụ hay nhiều miền độc lập.',
        'Các controls phát triển được tái sử dụng có đối chiếu hash từ vòng v3; controls xác nhận được chạy mới.',
        'Thời gian có kiểm chứng local/global và tải nhiều tiến trình, không dùng suy ra speedup.'])
    (root/'RESULTS.md').write_text('\n'.join(lines)+'\n')


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--jobs',type=int,default=3);a=p.parse_args();root=a.output
    if root.exists(): raise ValueError('new campaign directory required')
    prior=read_document(OLD/'selection.json')
    if old.code_hashes()!=prior['implementation_sha256']:
        raise RuntimeError('published v3 implementation changed; cannot reuse development controls')
    seen=set(DEV+old.CONFIRM)
    for path in (ROOT/'outputs').glob('json_*/**/protocol.json'):
        d=read_document(path)
        for key in ['seeds','development_seeds','confirmation_seeds']:
            seen.update(x for x in d.get(key,[]) if isinstance(x,int))
    if seen & set(FRESH): raise RuntimeError('fresh seeds previously registered')
    protocol=dict(created_utc=datetime.now(timezone.utc).isoformat(),development_seeds=DEV,
        fresh_seeds=FRESH,options={p:asdict(v) for p,v in PROFILES.items()},implementation_sha256=hashes(),
        batches=8,requests=120,contexts=4,review_top_k=10,followup_horizon=5,
        selection='Macro precision/full-target Pareto with v2 permission-recovery floor; max 3 representatives.',
        historical_controls='Reuse exact v3 development controls after original source-hash verification.')
    write_json(root/'preregistration.json',protocol)
    data=old.inputs(root)
    tasks=[(data,s,list(PROFILES),8,120,str(root/'development')) for s in DEV]
    with ProcessPoolExecutor(max_workers=a.jobs) as executor:
        dev=[r for rows in executor.map(run_task,tasks) for r in rows]
    historical=read_document(OLD/'development/results.json')
    dev.extend(r for r in historical if r['profile'] in CONTROLS)
    for seed in DEV:
        for context in data['contexts']:
            tape=read_document(root/'development'/f'seed_{seed}'/context/'tape.json')
            original=read_document(OLD/'development'/f'seed_{seed}'/context/'tape.json')
            if tape!=original:raise RuntimeError('reused control tape differs')
    write_json(root/'development/results.json',dev)
    frozen=selection(dev)
    frozen.update(frozen_at_utc=datetime.now(timezone.utc).isoformat(),fresh_seeds=FRESH,
                  implementation_sha256=hashes(),input_hashes={k:data[k] for k in
                      ['source_sha256','repairs_sha256','catalogue_sha256']})
    write_json(root/'selection.json',frozen)
    for name in frozen['implementation_sha256']:
        target=root/'evaluated_source'/name;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(ROOT/name,target)
    print('FROZEN',frozen['selected'],flush=True)
    if hashes()!=frozen['implementation_sha256']:raise RuntimeError('code changed')
    tasks=[(data,s,['p0','baseline','evidence-v2',*frozen['selected']],8,120,str(root/'confirmation')) for s in FRESH]
    with ProcessPoolExecutor(max_workers=a.jobs) as executor:
        confirmation=[r for rows in executor.map(run_task,tasks) for r in rows]
    if hashes()!=frozen['implementation_sha256']:raise RuntimeError('code changed after freeze')
    write_json(root/'confirmation/results.json',confirmation)
    report(root,dev,confirmation,frozen)
    print('FOLLOWUP_COMPLETE',flush=True)


if __name__=='__main__':main()
