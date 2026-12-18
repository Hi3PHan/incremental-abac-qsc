"""Check learned policies with native parsers/evaluators, outside every miner.

The native class-model end marker is mandatory metadata in the author reader.
This check evaluates exported ASTs; it never selects or rewrites mined rules.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.run_research import atomic_json
from src.research.baselines import JAVA,compile_bridge,run_process,require_success
from src.research.author_runners import compile_native
from src.research.evaluate import Evaluator,metrics
from src.research.io import abac_text,rule_from_json
from src.research.parser import parse
from src.research.reporting import oral_catalogue_text,oral_rules_text
from experiments.validate_research_sources import semantic_fingerprint


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def export_text(catalogue,rules):
    if catalogue.language=='ABAC':return abac_text(catalogue,rules)
    if catalogue.language!='ORAL2':raise ValueError('native export oracle requires ABAC or ORAL2 grammar')
    lines=oral_catalogue_text(catalogue).splitlines()
    first_object=next((i for i,line in enumerate(lines) if line.startswith('object(')),len(lines))
    lines.insert(first_object,'#endofclassmodel')
    return '\n'.join(lines)+'\n'+oral_rules_text(rules)


def check(spec,job,folder):
    source=ROOT/spec['path']
    if sha(source)!=spec['source_sha256']:raise ValueError('source SHA mismatch')
    dataset=parse(source,allow_source_repairs=True);e=Evaluator(dataset.catalogue)
    rules=[rule_from_json(r) for r in json.loads((job/'rules.json').read_text())]
    learned=folder/'learned.policy';learned.write_text(export_text(dataset.catalogue,rules))
    # The source Dataset parser requires a nonempty reference policy. Native
    # output syntax may represent an empty deny-all learned policy.
    parsed_rules=parse(learned).reference_rules if rules else ()
    if e.policy(parsed_rules)!=e.policy(rules):raise ValueError('exported rule AST semantics disagree')
    # Single-source Java execution keeps this adapter separate from the timed
    # miner/runtime classes, while reusing the unmodified author libraries.
    abac=compile_bridge('ABAC');oral=compile_native('learning')
    jars=list((ROOT/'vendor/research/abac_xu2015/ABACMining').rglob('*.jar'))
    cp=os.pathsep.join([str(abac),oral,*map(str,jars)])
    permissions=folder/'permissions.tsv';sizes=folder/'native_sizes.json'
    process=run_process([JAVA/'java','-XX:ActiveProcessorCount=1','-Xmx12g','--class-path',cp,
        ROOT/'experiments/nativecheck/ResearchOutputCheck.java',dataset.catalogue.language,learned,permissions,sizes],
        folder/'native',cwd=ROOT,timeout=spec.get('timeout_seconds',1800),memory_gib=16)
    require_success(process,'independent learned-policy oracle')
    native=e.permission_bits(tuple(line.split('\t')) for line in permissions.read_text().splitlines())
    ast=e.policy(rules);agreement=metrics(native,ast);native_sizes=json.loads(sizes.read_text())
    if agreement['fp'] or agreement['fn']:raise ValueError('native learned-policy evaluator disagrees')
    if native_sizes['native_wsc']!=sum(r.wsc for r in rules):raise ValueError('native learned-policy WSC disagrees')
    return dict(status='validated',**agreement,**native_sizes,process=process,
        export_sha256=sha(learned),learned_rules_sha256=sha(job/'rules.json'),
        oracle_role='independent post-run evaluator only',
        exporter_profile='catalogue_only_plus_learned_AST_with_native_class_end_marker')


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--input',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);ap.add_argument('--resume',action='store_true')
    args=ap.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((args.input/'manifest.json').read_text());reports=[]
    implementation=hashlib.sha256(Path(__file__).read_bytes()+
        (ROOT/'experiments/nativecheck/ResearchOutputCheck.java').read_bytes()+
        (ROOT/'src/research/reporting.py').read_bytes()+
        (ROOT/'src/research/io.py').read_bytes()+semantic_fingerprint().encode())
    for tree in ['vendor/research/abac_xu2015/ABACMining','vendor/research/dtrm/algorithms/learning-data-generator']:
        for path in sorted((ROOT/tree).rglob('*')):
            if path.is_file():implementation.update(str(path.relative_to(ROOT)).encode());implementation.update(path.read_bytes())
    implementation=implementation.hexdigest()
    for spec in manifest['jobs']:
        if spec.get('backend') not in {'bottomup','dtrm'}:continue
        job=args.input/'jobs'/spec['job_id'];folder=args.output/spec['job_id'];folder.mkdir(exist_ok=True)
        report=folder/'validation.json';result=json.loads((job/'result.json').read_text()) if (job/'result.json').exists() else {}
        previous=json.loads(report.read_text()) if report.exists() else {}
        if (args.resume and previous.get('status')=='validated' and previous.get('implementation_sha256')==implementation
            and previous.get('source_sha256')==spec['source_sha256'] and previous.get('code_sha256')==spec['code_sha256']
            and (job/'rules.json').exists() and previous.get('learned_rules_sha256')==sha(job/'rules.json')):
            row=previous
        else:
            try:
                if result.get('status')!='completed':raise ValueError('mining result incomplete; output gate not satisfied')
                row=check(spec,job,folder)
            except Exception as exc:row=dict(status=getattr(exc,'status','failed'),error=f'{type(exc).__name__}: {exc}')
            row.update(job_id=spec['job_id'],dataset=spec['dataset'],backend=spec['backend'],
                       source_sha256=spec['source_sha256'],implementation_sha256=implementation)
            row['code_sha256']=spec['code_sha256']
            atomic_json(report,row)
        reports.append(row);atomic_json(args.output/'validation.json',reports)
        print(spec['dataset'],spec['backend'],row['status'],row.get('native_wsc',row.get('error')),flush=True)
    if not reports:raise ValueError('manifest contains no expected integrated-policy output gates')
    return any(r['status']!='validated' for r in reports)


if __name__=='__main__':raise SystemExit(main())
