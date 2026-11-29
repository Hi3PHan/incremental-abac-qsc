"""Timing-only controller amendment; frozen quality source, gates and artifacts stay intact."""
from pathlib import Path
import json,hashlib,shutil,sys,os
from datetime import datetime,timezone
BASE=Path(__file__).resolve().parent;sys.path.insert(0,str(BASE))
import run_workforce_only as d
OUT=d.OUT
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()

def timing_run_one(out,m,stage,ds,seed,profile,strategy,repetition=0):
 assert stage in {'timing_warmup','timing'} and not d.c.TRACE
 row=d.c.run_one(d.c.legacy.Study(out,m),stage,ds,seed,profile,strategy,repetition=repetition)
 # No operational/evaluation trace is exported in timing mode. Quality was
 # already audited; the timing loop checks exact policy and feedback against it.
 folder=out/row['folder'];account=d.read(folder/'scope_accounting.json')
 account['intrinsic_Q_trace_built']=d.read(folder/'config.json')['review_selection_mode']=='q_global'
 d.write_json(folder/'scope_accounting.json',account)
 row['artifact_hashes']={p.name:d.sha_file(p) for p in folder.iterdir() if p.is_file() and p.name not in {'summary.json','failure.json'}}
 d.write_json(folder/'summary.json',row);return row

def main():
 assert os.environ.get('PYTHONHASHSEED')=='0'
 assert d.read(OUT/'pilot_decision.json')['passed'] and d.read(OUT/'pilot_decision.json')['correctness']
 m=d.read(OUT/'manifest.json');d.unchanged(OUT,m)
 names=['frozen_source.json','study_design.json','config_contract.json','pilot_protocol.json','seed_registry.json','pilot_index.json','pilot_decision.json','pilot_summary.csv','pilot_seed_metrics.csv','pilot_paired_confidence_intervals.csv','pilot_independent_audit.json']
 hashes={n:sha(OUT/n) for n in names}
 protocol=OUT/'timing_resume_protocol.json';assert not protocol.exists(),'Review an existing timing amendment rather than silently restarting it'
 archive=OUT/'timing_controller_attempts/attempt_1';archive.mkdir(parents=True)
 for name in ['workflow.log','frozen_source.json','pilot_protocol.json','run_inventory.csv']:
  if (OUT/name).exists():shutil.copyfile(OUT/name,archive/name)
 abandoned=list((OUT/'runs/timing_warmup').glob('**/summary.json'))
 assert len(abandoned)==1 and not list((OUT/'runs/timing').glob('**/summary.json'))
 preserved=[]
 for summary in abandoned:
  row=d.read(summary);folder=summary.parent;destination=archive/'aborted_warmup'/folder.name
  shutil.move(str(folder),destination)
  preserved.append(dict(original_folder=row['folder'],preserved_folder=str(destination.relative_to(OUT)),stage=row['stage'],method=row['method'],seed=row['seed'],reason='Controller attempted trace-dependent quality normalization although timing disables trace; discard aborted warm-up before restarting the complete serial timing matrix. Not selected by measured performance.'))
 payload=dict(locked_at_utc=datetime.now(timezone.utc).isoformat(),scope='Timing postprocessing only: skip trace-dependent quality normalizer. No algorithm/config/gate/quality changes.',quality_already_completed_and_audited=True,quality_workflow_signature=d.read(OUT/'frozen_source.json')['workflow_signature'],timing_controller_sha256=sha(Path(__file__)),frozen_quality_files_sha256=hashes,discarded_unfinished_warmups=preserved,valid_matrix='24 fresh serial runs after controller fix:6 warmups+18measure,3 first confirmation seeds,WF only,V/QSW,3repeat',before_resumed_measurements=True)
 d.write_json(protocol,payload)
 d.c.TRACE=False;d.c.activate();d.run_one=timing_run_one
 d.timing(OUT,m)
 assert all(sha(OUT/n)==digest for n,digest in hashes.items());d.unchanged(OUT,m)
 d.report(OUT,m)
 d.write_json(OUT/'timing_resume_completion.json',dict(status='passed',quality_files_unchanged=True,source_and_config_unchanged=True,valid_runs=24,discarded_aborted_warmups=len(preserved),timing_controller_sha256=sha(Path(__file__))))
 print('TIMING-ONLY AMENDMENT COMPLETE: quality and locked protocol unchanged',flush=True)
if __name__=='__main__':main()
