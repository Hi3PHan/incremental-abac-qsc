"""Run the approved stages sequentially with persistent progress and reports."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter
import yaml

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.run_research import fingerprint


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config',type=Path,default=ROOT/'experiments/research_protocol_v2.yaml')
    ap.add_argument('--output',type=Path,default=ROOT/'outputs/research/campaign_v2')
    ap.add_argument('--stages',nargs='+');ap.add_argument('--plan-only',action='store_true')
    args=ap.parse_args();cfg=yaml.safe_load(args.config.read_text());out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    code=fingerprint();start=perf_counter();status=dict(code_sha256=code,state='validating',stages=[])
    def persist():(out/'campaign.json').write_text(json.dumps(status,indent=2)+'\n')
    if not args.plan_only:
        persist();validation=subprocess.run([sys.executable,ROOT/'experiments/validate_research_sources.py','--resume'],cwd=ROOT)
        if validation.returncode:status.update(state='source_gate_failed');persist();return 1
        graph_validation=subprocess.run([sys.executable,ROOT/'experiments/validate_research_graphs.py','--resume'],cwd=ROOT)
        if graph_validation.returncode:status.update(state='graph_conversion_gate_failed');persist();return 1
    folders=[]
    for stage in cfg['campaign']:
        if args.stages and stage['name'] not in args.stages:continue
        folder=out/stage['name'];folders.append(folder)
        command=[sys.executable,str(ROOT/'experiments/run_research.py'),'--phase',stage['phase'],'--output',str(folder),'--resume',
                 '--reuse-dir',str(out),'--protocol',str(args.config.resolve()),'--tracks',*stage['tracks']]
        for key in ['ids','methods','arms','scenarios','seeds']:
            if key in stage:command+=['--'+key.replace('_','-'),*map(str,stage[key])]
        if args.plan_only:command+=['--plan-only']
        if fingerprint()!=code:status.update(state='code_changed_checkpoint');persist();return 2
        row=dict(name=stage['name'],state='planning' if args.plan_only else 'running',command=command);status['stages'].append(row)
        status.update(state=row['state'],current_stage=stage['name']);persist()
        print(f"STAGE {stage['name']}",flush=True)
        result=subprocess.run(command,cwd=ROOT)
        progress=folder/'progress.json'
        if progress.exists():row['progress']=json.loads(progress.read_text())
        row.update(state='planned' if args.plan_only else 'finished',returncode=result.returncode)
        if result.returncode and not progress.exists():
            status.update(state='runner_infrastructure_failed');persist();return result.returncode
        persist()
        if not args.plan_only:
            subprocess.run([sys.executable,ROOT/'experiments/analyze_research.py','--inputs',*map(str,folders),
                           '--output',str(out/'analysis')],cwd=ROOT,check=True)
            if stage['name'].startswith('pilot'):
                results=folder/'results.json'
                failures=[r for r in json.loads(results.read_text()) if r.get('failure_kind') in
                    {'semantic_gate_failure','reproducibility_gate_failure'}] if results.exists() else []
                if failures:
                    status.update(state='pilot_gate_failed',blocking_jobs=[r['job_id'] for r in failures]);persist();return 2
    status.update(state='planned' if args.plan_only else 'finished',elapsed_seconds=perf_counter()-start);persist()
    return 0

if __name__=='__main__':raise SystemExit(main())
