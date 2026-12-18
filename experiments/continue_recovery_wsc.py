"""Persistent sequential controller; stage locks make explicit resume auditable."""
import json
from pathlib import Path
import subprocess
import sys
from time import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.run_recovery_wsc import OUT,PYTHON
from src.research.population_generator_v1 import write_json


def main():
    for stage in ['fit','capacity','source','validation','select','test','report','plot']:
        command=([PYTHON,ROOT/'experiments/report_recovery_wsc.py'] if stage=='report' else
                 [PYTHON,ROOT/'experiments/plot_recovery_wsc_comparators.py'] if stage=='plot' else
                 [PYTHON,ROOT/'experiments/run_recovery_wsc.py','--'+stage])
        write_json(OUT/'controller_status.json',dict(stage=stage,status='running',time=time()))
        print(json.dumps(dict(stage=stage,status='started')),flush=True)
        result=subprocess.run(list(map(str,command)),cwd=ROOT)
        if result.returncode:
            write_json(OUT/'controller_status.json',dict(stage=stage,status='failed',returncode=result.returncode,time=time()))
            raise SystemExit(result.returncode)
    write_json(OUT/'controller_status.json',dict(stage='complete',status='completed',time=time()))


if __name__=='__main__':main()
