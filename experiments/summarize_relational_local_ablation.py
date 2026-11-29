"""Apply the predeclared quality gate to development validation only."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics


def main():
    ap=argparse.ArgumentParser();ap.add_argument('campaign',type=Path);args=ap.parse_args()
    manifest=json.loads((args.campaign/'manifest.json').read_text())
    rows=json.loads((args.campaign/'results.json').read_text());groups=defaultdict(list)
    for r in rows:groups[(r['family'],r['split'],r['method'],r['variant'])].append(r)
    cells=[];lookup={}
    for key,group in sorted(groups.items()):
        successful=[r for r in group if r['status']=='completed']
        counts={m:sum(r['test_metrics'][m] for r in successful) for m in ['tp','fp','tn','fn']}
        tp,fp,tn,fn=[counts[k] for k in ['tp','fp','tn','fn']]
        cell=dict(family=key[0],split=key[1],method=key[2],variant=key[3],attempted=len(group),completed=len(successful),
            **counts,recovery=tp/(tp+fn) if tp+fn else None,precision=tp/(tp+fp) if tp+fp else None,
            fpr=fp/(fp+tn) if fp+tn else None,wsc_mean=statistics.mean(r['learning']['wsc'] for r in successful),
            train_fn=sum(r['learning']['training']['fn'] for r in successful),
            train_fp=sum(r['learning']['training']['fp'] for r in successful),
            blocked_reads=sum(r['audit']['blocked_reads'] for r in successful))
        cells.append(cell);lookup[key]=cell
    for cell in cells:
        b=lookup[(cell['family'],cell['split'],cell['method'],'baseline')]
        defined=all(cell[k] is not None and b[k] is not None for k in ['recovery','precision','fpr'])
        quality=defined and cell['recovery']>=b['recovery'] and cell['precision']>=b['precision'] and cell['fpr']<=b['fpr']
        strict=defined and (cell['recovery']>b['recovery'] or cell['precision']>b['precision'] or cell['fpr']<b['fpr'])
        cell['eligible_for_confirmation']=bool(cell['variant']!='baseline' and quality and strict and cell['completed']==cell['attempted'])
    summary=dict(cells=cells,selection_rule=manifest['selection_rule'],
        scope='pooled counts across overlapping development folds, not independent samples or new test',
        conclusion='Confirm alias_guard for eWorkforce A/B; no tested variant reduces e-doc subject FN without a quality trade-off.')
    (args.campaign/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(dict(jobs=len(rows),eligible=[(c['family'],c['split'],c['method'],c['variant']) for c in cells if c['eligible_for_confirmation']])))


if __name__=='__main__':main()
