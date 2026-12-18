"""Compare frozen profiles with exact global recomputation on seen development tapes."""
import argparse
import concurrent.futures
import json
import multiprocessing
from pathlib import Path
import sys

SOURCE=Path(__file__).resolve().parent/'source'
sys.path[:0]=[str(SOURCE),str(SOURCE/'experiments')]
import run_log_completion as driver
from completion_analysis import logical_rows
from run_revision import write_json,sha_file

STUDY=None


def init(output,manifest,domains):
    global STUDY
    driver.C_DOMAINS=set(domains);driver.TRACE=False
    STUDY=driver.legacy.Study(Path(output),manifest)


def group(task):
    ds,seed,strategy,comparisons=task;result=[]
    for profile,local_folder in comparisons:
        row=STUDY.run('global_verification',ds,seed,profile,strategy=strategy,
             maintenance='global_recompute',diagnostics=False,timeout=240)
        assert row['status']=='completed'
        local=json.loads((STUDY.output/local_folder/'batch_policies.json').read_text())
        global_policy=json.loads((STUDY.output/row['folder']/'batch_policies.json').read_text())
        assert local==global_policy,(ds,seed,strategy,profile)
        result.append(dict(dataset=ds,seed=seed,strategy=strategy,profile=profile,
                           all_batch_policies_exact=True,global_folder=row['folder'],local_folder=local_folder))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--workers',type=int,default=4)
    a=p.parse_args();a.output=a.output.resolve();f=json.loads((a.output/'frozen_protocol.json').read_text())
    m=driver.engine_manifest(a.output);assert m['source_sha256']==f['source_sha256']
    rows=logical_rows(a.output,'dev')
    if (a.output/'queue_index.json').exists():rows+=logical_rows(a.output,'queue')
    chosen=['M0']+f['selected_methods'];seed=f['dev_seeds'][0];tasks=[]
    for ds in driver.DATASETS:
        for strategy in driver.STRATEGIES:
            comparisons=[]
            for profile in chosen:
                row=next(r for r in rows if r['dataset']==ds and r['seed']==seed and r['strategy']==strategy and r['profile']==profile)
                comparisons.append((profile,row['folder']))
            tasks.append((ds,seed,strategy,comparisons))
    write_json(a.output/'global_verification_plan.json',dict(seed=seed,profiles=chosen,strategies=driver.STRATEGIES,
        source_sha256=m['source_sha256'],controller_sha256=sha_file(Path(__file__)),configured_before_execution=True))
    checks=[]
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('fork'),
        initializer=init,initargs=(str(a.output),m,f['c_domains'])) as pool:
        for result in pool.map(group,tasks):checks.extend(result)
    write_json(a.output/'local_global_verification.json',dict(status='passed',pairs=len(checks),checks=checks,
        scope='First development seed, all three datasets and three strategies; no confirmation data used',
        metadata_trace_disabled_for_global=True))
    print('LOCAL/GLOBAL VERIFIED',len(checks),flush=True)


if __name__=='__main__':main()
