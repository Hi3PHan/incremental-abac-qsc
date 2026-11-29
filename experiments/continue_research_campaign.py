"""One-time serialized continuation after a controller-only checkpoint.

Never run two timed campaigns at once or resume through a scientific gate error.
"""
import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.run_research import algorithm_fingerprint,fingerprint


def decision(state,observed_code,predecessor_code,expected_algorithm,current_algorithm):
    if current_algorithm!=expected_algorithm:
        return 'algorithm_changed'
    if observed_code!=predecessor_code:
        return 'another_controller_started'
    if state=='code_changed_checkpoint':
        return 'resume'
    if state=='finished':
        return 'already_finished'
    if state in {'source_gate_failed','graph_conversion_gate_failed','pilot_gate_failed','runner_infrastructure_failed'}:
        return 'gate_failed'
    return 'wait'


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--timeout-seconds',type=float,default=7200)
    args=ap.parse_args();out=args.output.resolve()
    lock=(out/'continuation.lock').open('a')
    try:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        print('Another serialized continuation already owns this campaign.',flush=True)
        return 0
    campaign=out/'campaign.json';initial=json.loads(campaign.read_text())
    predecessor=initial['code_sha256'];controller=fingerprint();algorithm=algorithm_fingerprint()
    stage=out/initial['current_stage']/'manifest.json'
    manifest=json.loads(stage.read_text())
    if manifest.get('algorithm_sha256')!=algorithm:
        raise ValueError('Continuation requires the same proven algorithm hash')
    if predecessor==controller:
        raise ValueError('No controller-only change to continue; do not duplicate a running campaign')
    marker=out/'continuation.json'
    status=dict(state='waiting_for_predecessor',predecessor_code_sha256=predecessor,
                controller_sha256=controller,algorithm_sha256=algorithm)
    def save():
        temporary=marker.with_suffix('.tmp');temporary.write_text(json.dumps(status,indent=2)+'\n');temporary.replace(marker)
    save();start=time.monotonic()
    print('Waiting for the existing campaign to finish its current timed job.',flush=True)
    while time.monotonic()-start<args.timeout_seconds:
        try:
            current=json.loads(campaign.read_text())
        except json.JSONDecodeError:
            # The predecessor can be in the middle of replacing its checkpoint.
            time.sleep(1)
            continue
        action=decision(current['state'],current['code_sha256'],predecessor,algorithm,algorithm_fingerprint())
        if fingerprint()!=controller:
            action='controller_changed_again'
        if action=='resume':
            status.update(state='resuming');save()
            print('Predecessor checkpoint complete; resuming with identical algorithm and retained artifacts.',flush=True)
            result=subprocess.run([sys.executable,ROOT/'experiments/run_research_campaign.py','--output',out],cwd=ROOT)
            status.update(state='continuation_finished',returncode=result.returncode);save()
            return result.returncode
        if action!='wait':
            status.update(state=action);save();print(action,flush=True)
            return 0 if action in {'already_finished','another_controller_started'} else 2
        time.sleep(10)
    status.update(state='predecessor_wait_timeout');save();return 2


if __name__=='__main__':raise SystemExit(main())
