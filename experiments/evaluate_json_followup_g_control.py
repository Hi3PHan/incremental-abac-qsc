"""Supplementary matched G control; never changes the frozen selection."""
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import argparse
import hashlib
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments import evaluate_json_balanced as old
from experiments.evaluate_json_followup import run_task
from src.incremental.json_mining import read_document, write_json


def main():
    p=argparse.ArgumentParser();p.add_argument('--campaign',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--jobs',type=int,default=2)
    a=p.parse_args();root=a.output
    if root.exists():raise ValueError('new control directory required')
    frozen=read_document(a.campaign/'selection.json')
    write_json(root/'protocol.json',dict(recorded_utc=datetime.now(timezone.utc).isoformat(),
        seeds=frozen['fresh_seeds'],profiles=['evidence-v3-g'],
        kind='supplemental control registered after selection; does not affect selection or promotion gate',
        selection_sha256=hashlib.sha256((a.campaign/'selection.json').read_bytes()).hexdigest(),
        runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        batches=8,requests=120,review_top_k=10))
    data=old.inputs(root)
    tasks=[(data,s,['evidence-v3-g'],8,120,str(root)) for s in frozen['fresh_seeds']]
    with ProcessPoolExecutor(max_workers=a.jobs) as executor:
        rows=[r for rs in executor.map(run_task,tasks) for r in rs]
    for seed in frozen['fresh_seeds']:
        for cid in data['contexts']:
            first=read_document(root/f'seed_{seed}'/cid/'tape.json')
            second=read_document(a.campaign/'confirmation'/f'seed_{seed}'/cid/'tape.json')
            if first!=second:raise RuntimeError('supplemental control tape differs')
    write_json(root/'results.json',rows)
    print('G_CONTROL_COMPLETE',flush=True)


if __name__=='__main__':main()
