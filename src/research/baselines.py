"""Isolated author baseline processes with resource limits and auditable adapters."""
from __future__ import annotations

import json
import os
from pathlib import Path
import resource
import subprocess
from time import perf_counter, sleep
import psutil

ROOT = Path(__file__).resolve().parents[2]
JAVA = ROOT / '.research-runtime/java/jdk-17.0.16+8/bin'


class ProcessFailure(RuntimeError):
    def __init__(self,stage,result):
        self.process_result=result;self.status=result['status']
        super().__init__(f"{stage}: {self.status} (exit {result['returncode']}); inspect stage stdout/stderr")


def require_success(result,stage):
    if result['status']!='completed':raise ProcessFailure(stage,result)


def verify_acl_csv(path,evaluator,expected):
    import csv
    start=perf_counter()
    with Path(path).open(newline='') as f:
        rows=list(csv.DictReader(f))
    predicted=evaluator.permission_bits((r['Subject'],r['Resource'],r['Action']) for r in rows)
    if predicted!=expected:raise ValueError('author feature generator ACL differs from verified input ACL')
    return dict(rows=len(rows),distinct_permissions=predicted.bit_count(),seconds=perf_counter()-start,status='matched')


def limited_environment():
    return dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
                NUMEXPR_NUM_THREADS='1', PYTHONHASHSEED='0', MPLBACKEND='Agg')


def run_process(command, folder, *, cwd=None, timeout=1800, memory_gib=16):
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    start = perf_counter(); peak = 0; status = 'completed'
    with (folder/'stdout.txt').open('w') as out, (folder/'stderr.txt').open('w') as err:
        process = subprocess.Popen(list(map(str, command)), cwd=cwd, env=limited_environment(),
                                   stdout=out, stderr=err, start_new_session=True)
        monitor = psutil.Process(process.pid)
        while process.poll() is None:
            try:
                processes = [monitor] + monitor.children(recursive=True)
                rss = sum(p.memory_info().rss for p in processes if p.is_running())
                peak = max(peak, rss)
                if rss > memory_gib * 1024**3:
                    status = 'memory_limit'
                elif perf_counter() - start > timeout:
                    status = 'timeout'
                if status != 'completed':
                    import signal
                    # Nested baseline adapters start their own sessions. Kill
                    # descendants explicitly before terminating the worker group.
                    for child in reversed(monitor.children(recursive=True)):
                        try: child.kill()
                        except psutil.Error: pass
                    os.killpg(process.pid, signal.SIGKILL)
                    break
            except psutil.Error:
                pass
            sleep(0.05)
        returncode = process.wait()
    if returncode and status == 'completed':
        status = 'failed'
    result = dict(status=status, returncode=returncode, wall_seconds=perf_counter()-start,
                  peak_rss_bytes=peak, command=list(map(str, command)), timeout_seconds=timeout,
                  memory_limit_gib=memory_gib)
    (folder/'process.json').write_text(json.dumps(result, indent=2)+'\n')
    return result


def compile_bridge(language):
    target = ROOT / '.research-runtime/classes' / language
    marker = target / ('ResearchAbacBridge.class' if language == 'ABAC' else 'ResearchOralBridge.class')
    bridge = ROOT / 'experiments/java' / (marker.stem + '.java')
    helper=ROOT/'experiments/java/ResearchFlatExport.java'
    if marker.exists() and marker.stat().st_mtime >= max(bridge.stat().st_mtime,helper.stat().st_mtime if language=='ABAC' else 0):
        return target
    if language == 'ABAC':
        source = ROOT/'vendor/research/abac_xu2015/ABACMining'
        sources = list((source/'src').rglob('*.java'))
        sources.append(helper)
        jars = list(source.rglob('*.jar'))
    else:
        source = ROOT/'vendor/research/dtrm/algorithms/learning-data-generator'
        sources = list((source/'src').glob('*.java'))
        jars = list((source/'libs').glob('*.jar'))
    target.mkdir(parents=True, exist_ok=True)
    argsfile = target/'sources.args'
    argsfile.write_text('\n'.join('"'+str(p)+'"' for p in [*sources, bridge])+'\n')
    command = [JAVA/'javac', '-encoding', 'UTF-8', '-cp', os.pathsep.join(map(str,jars)),
               '-d', target, '@'+str(argsfile)]
    result = run_process(command, target/'compile', timeout=120)
    if result['status'] != 'completed':
        raise RuntimeError(f'{language} author compilation failed; see {target}/compile/stderr.txt')
    return target


def author_permissions(path, language, folder, *, mine=False, timeout=1800):
    classes = compile_bridge(language)
    if language == 'ABAC':
        jars = list((ROOT/'vendor/research/abac_xu2015/ABACMining').rglob('*.jar'))
    else:
        jars = list((ROOT/'vendor/research/dtrm/algorithms/learning-data-generator/libs').glob('*.jar'))
    cp = os.pathsep.join(map(str, [classes, *jars]))
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    permissions = folder/'permissions.tsv'
    if language == 'ABAC':
        command = [JAVA/'java', '-XX:ActiveProcessorCount=1', '-Xmx12g', '-cp', cp, 'ResearchAbacBridge',
                   'mine' if mine else 'labels', Path(path).resolve(), permissions, folder/'rules.txt']
    else:
        if mine:
            raise ValueError('ORAL bridge exports evaluator permissions only; DTRM needs its two phases')
        command = [JAVA/'java', '-XX:ActiveProcessorCount=1', '-Xmx12g', '-cp', cp, 'ResearchOralBridge', Path(path).resolve(), permissions]
    result = run_process(command, folder, timeout=timeout)
    require_success(result,'author evaluator/baseline')
    if not permissions.exists():raise RuntimeError(f'author evaluator/baseline produced no output: {folder}')
    rows = [tuple(line.split('\t')) for line in permissions.read_text().splitlines()]
    return rows, result
