"""Summarize a single immutable source version; do not pool changing code."""
import argparse
from collections import Counter,defaultdict
import csv
import json
from pathlib import Path
import statistics


def csv_rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def report(output,stage,source=None):
    rows=[json.loads(p.read_text()) for p in (output/"runs"/stage).glob("*/*/summary.json")]
    sources={r["source_sha256"] for r in rows}
    if source is None:
        if len(sources)!=1:
            raise ValueError("select exactly one --source; changing source versions must not be pooled")
        source=next(iter(sources))
    rows=[r for r in rows if r["source_sha256"]==source]
    lines=[f"# Chẩn đoán ABAC — {stage}","",f"Source SHA-256: `{source}`.",
           f"Hoàn tất {len(rows)} lượt. Seed: {sorted({r['seed'] for r in rows})}.",
           "Các số là exploratory trên request stream của ba policy domain cố định; không phải kiểm định cuối.","",
           "| Dataset | Hold-out | Method | Exposure | n | Full recovery | Partial target coverage | WSC | Review precision |",
           "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    groups=defaultdict(list)
    for r in rows:
        groups[r['dataset'],r['strategy'],r['method'],str(r.get('exposure','—'))].append(r)
    for key,group in sorted(groups.items()):
        metrics=[statistics.mean(r[k] for r in group) for k in
                 ('heldout_recovery_rate','target_coverage_macro','final_policy_wsc','review_precision')]
        lines.append('| '+' | '.join([*key,str(len(group)),*[f'{v:.4f}' for v in metrics]])+' |')
    lines += ["","## Bằng chứng từ trace (không coi label là chứng minh nhân quả)",""]
    for dataset in sorted({r['dataset'] for r in rows}):
        selected=[r for r in rows if r['dataset']==dataset and r['method']=='selected']
        if not selected:
            continue
        misleading=0;after=reviewed=0;labels=Counter();generation=Counter();cost=Counter()
        for r in selected:
            folder=output/r['folder']
            observable_targets=len(csv_rows(folder/'targets.csv'))
            trace=csv_rows(folder/'holdout_trace.csv') if (folder/'holdout_trace.csv').exists() else []
            for t in trace:
                if int(t['batch_id'])==r['batches']-1:
                    labels[t['stalled_at']]+=1
                    misleading+=t['stalled_at']=='no_observed_demand' and int(t['cumulative_observed_unique'])>0
            full=False
            for b in csv_rows(folder/'batch_metrics.csv'):
                reviewed+=int(b['reviewed'])
                if full:
                    after+=int(b['reviewed'])
                if observable_targets and int(b['active_heldout_count'])==observable_targets and int(b['recovered_heldout_count'])==observable_targets:
                    full=True
            for batch in (json.loads((folder/'candidate_generation.json').read_text()) if (folder/'candidate_generation.json').exists() else []):
                for k,v in batch.items():
                    if k!='batch_id' and isinstance(v,int):
                        generation[k]+=v
            for c in csv_rows(folder/'wsc_breakdown.csv'):
                cost[c['source']]+=int(c['wsc'])
        lines += [f"### {dataset}","",
                  f"- Label cuối run: `{dict(labels)}`. Có {misleading} target mang label no_observed_demand ở batch cuối nhưng đã được quan sát trong lịch sử.",
                  f"- Review sau khi mọi target đã hoàn tất: {after}/{reviewed} lượt ({after/max(1,reviewed):.1%}). Đây là chẩn đoán, không dùng trạng thái target ẩn làm điều kiện dừng cho miner.",
                  f"- WSC trung bình theo nguồn: `{ {k:round(v/len(selected),2) for k,v in cost.items()} }`.",
                  f"- Counters sinh candidate của selected: `{dict(generation)}`.",""]
        gen=[r for r in rows if r['dataset']==dataset and r['method']=='generalize']
        counts=Counter()
        for r in gen:
            for b in (json.loads((output/r['folder']/'candidate_generation.json').read_text()) if (output/r['folder']/'candidate_generation.json').exists() else []):
                for k in ('batch_budget_exhausted','source_budget_exhausted','generalizations_attempted'):
                    counts[k]+=b.get(k,0)
        if gen:
            lines += [f"Generalization counters: `{dict(counts)}`. Counter là lần xuất hiện trong batch, không phải số failure độc lập.",""]
    lines += ["## Hướng can thiệp tiếp theo","",
              "1. Exposure sweep trên logical windows cố định để kiểm tra thiếu bằng chứng.",
              "2. Bypass triage / grammar one-sided / all-review / no-risk theo failure; so cùng tape.",
              "3. Định lượng budget và thứ tự generalization trước khi tăng độ sâu search.",
              "4. Compaction online giữ Sem, so WSC cùng coverage. Time của lượt diagnostics không dùng để claim speedup.","",
              "Raw tape, source ZIP, batch/final policy, target trace và candidate decisions nằm trong thư mục runs; audit.json kiểm tra lại từ các artifact này."]
    target=output/f"REPORT_{stage}_{source[:12]}.md"
    target.write_text('\n'.join(lines)+'\n')
    print(target)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--stage',default='diagnostics')
    p.add_argument('--source')
    args=p.parse_args()
    report(args.output.resolve(),args.stage,args.source)
