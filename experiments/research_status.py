"""Read checkpoints without starting another benchmark or changing any job."""
import argparse
from collections import Counter
from datetime import datetime,timezone
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def status(folder):
    folder=folder.resolve();campaign=folder/'campaign.json'
    report=dict(observed_at=datetime.now(timezone.utc).isoformat(),output=str(folder),stages=[])
    if campaign.exists():report['campaign']=json.loads(campaign.read_text())
    continuation=folder/'continuation.json'
    if continuation.exists():report['continuation']=json.loads(continuation.read_text())
    for manifest in sorted(folder.glob('*/manifest.json')):
        content=json.loads(manifest.read_text());counts=Counter();active=[];duration=[]
        for spec in content['jobs']:
            job=manifest.parent/'jobs'/spec['job_id'];result=job/'result.json'
            if result.exists():
                row=json.loads(result.read_text());counts[row['status']]+=1
                if row.get('process'):duration.append(row['process']['wall_seconds'])
            else:
                counts['pending']+=1
                if (job/'spec.json').exists():
                    item=dict(job_id=spec['job_id'],dataset=spec['dataset'],method=spec['method'],track=spec['track'])
                    if (job/'batches.json').exists():item['checkpoint_batches']=len(json.loads((job/'batches.json').read_text()))
                    active.append(item)
        report['stages'].append(dict(stage=manifest.parent.name,planned=len(content['jobs']),statuses=dict(counts),
                                    recorded_wall_seconds=sum(duration),active_or_interrupted_jobs=active,
                                    code_sha256=content['code_sha256']))
    return report


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=Path,default=ROOT/'outputs/research/verified_campaign')
    ap.add_argument('--json',action='store_true');args=ap.parse_args();report=status(args.output)
    if args.json:print(json.dumps(report,indent=2))
    else:
        print('Campaign:',report.get('campaign',{}).get('state','no campaign checkpoint'))
        if 'continuation' in report:print('Serialized continuation:',report['continuation']['state'])
        for stage in report['stages']:
            print(stage['stage'],stage['planned'],stage['statuses'])
            for item in stage['active_or_interrupted_jobs']:print('  Active/interrupted:',item)

if __name__=='__main__':main()
