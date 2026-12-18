"""Simplify reference ORAL policies with native code, outside every miner.

This evaluator artifact is for structural comparison, not feature generation,
hyperparameter selection, proposal ranking or review input.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.validate_research_sources import entries,semantic_fingerprint
from src.research.author_runners import compile_native,native_config
from src.research.baselines import JAVA,run_process,require_success
from src.research.evaluate import Evaluator,metrics
from src.research.parser import parse
from src.research.io import prepare_source,rule_json


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build(entry,folder):
    source=ROOT/entry['path']
    if sha(source)!=entry['sha256']:raise ValueError('reference raw source changed')
    ds=parse(source,allow_source_repairs=True)
    if ds.catalogue.language!='ORAL2':raise ValueError('native DTRM reference simplification is only ORAL')
    canonical=prepare_source(ds,source,folder)
    rules_only=folder/'original.rules'
    rules_only.write_text('\n'.join(l for l in canonical.read_text().splitlines() if l.strip().startswith('rule('))+'\n')
    out=folder/'simplified.rules';permissions=folder/'permissions.tsv'
    process=run_process([JAVA/'java','-XX:ActiveProcessorCount=1','-Xmx12g','-cp',compile_native('dtrm'),
        'ResearchNativeBridge','dtrm',canonical,out,permissions,folder/'timing.json',native_config(folder),rules_only],
        folder/'native',timeout=3600,memory_gib=16)
    require_success(process,'reference-only native merge/simplify')
    metadata='\n'.join(l for l in canonical.read_text().splitlines() if not l.strip().startswith('rule('))
    policy=folder/'simplified_reference.abac_txt';policy.write_text(metadata+'\n'+out.read_text())
    simplified=parse(policy).reference_rules;e=Evaluator(ds.catalogue);expected=e.policy(ds.reference_rules)
    native=e.permission_bits(tuple(l.split('\t')) for l in permissions.read_text().splitlines())
    if native!=e.policy(simplified) or native!=expected:raise ValueError('reference simplification changed authorization semantics')
    native_timing=json.loads((folder/'timing.json').read_text());wsc=sum(r.wsc for r in simplified)
    if wsc!=native_timing['author_wsc']:raise ValueError('native simplified reference WSC disagrees')
    (folder/'rules.json').write_text(json.dumps([rule_json(r) for r in simplified],indent=2)+'\n')
    return dict(status='validated',**metrics(native,expected),raw_reference_wsc=sum(r.wsc for r in ds.reference_rules),
        simplified_reference_wsc=wsc,rules=len(simplified),process=process,**native_timing,
        semantic_sha256=semantic_fingerprint(),reference_kind='native_simplified_original',
        miner_access='forbidden; independent evaluator only',configuration_sha256=sha(folder/'native.conf'))


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--ids',nargs='+')
    ap.add_argument('--output',type=Path,default=ROOT/'outputs/research/dtrm_references');ap.add_argument('--resume',action='store_true')
    args=ap.parse_args();rows=[];args.output.mkdir(parents=True,exist_ok=True)
    digest=hashlib.sha256(Path(__file__).read_bytes()+(ROOT/'experiments/java/ResearchNativeBridge.java').read_bytes()+
        (ROOT/'src/research/author_runners.py').read_bytes()+semantic_fingerprint().encode())
    for path in sorted((ROOT/'vendor/research/dtrm/algorithms/improve-policy').rglob('*')):
        if path.is_file():digest.update(str(path.relative_to(ROOT)).encode());digest.update(path.read_bytes())
    implementation=digest.hexdigest()
    corpus=[e for e in entries() if e['group'] in {'rebac_oral_full','rebac_iyer_comparison'}]
    if args.ids:
        unknown=set(args.ids)-{e['id'] for e in corpus}
        if unknown:raise ValueError(f'unknown ORAL references: {sorted(unknown)}')
        corpus=[e for e in corpus if e['id'] in args.ids]
    if not corpus:raise ValueError('no ORAL reference datasets selected')
    for entry in corpus:
        folder=args.output/entry['id'];folder.mkdir(parents=True,exist_ok=True);report=folder/'validation.json'
        previous=json.loads(report.read_text()) if report.exists() else {}
        if (args.resume and previous.get('status')=='validated'
            and previous.get('source_sha256')==entry['sha256'] and previous.get('implementation_sha256')==implementation
            and (folder/'rules.json').exists() and previous.get('rules_sha256')==sha(folder/'rules.json')):
            row=previous
        else:
            try:row=build(entry,folder)
            except Exception as exc:row=dict(status=getattr(exc,'status','failed'),error=f'{type(exc).__name__}: {exc}')
            row.update(dataset=entry['id'],source_sha256=entry['sha256'],implementation_sha256=implementation)
            if row['status']=='validated':row['rules_sha256']=sha(folder/'rules.json')
            report.write_text(json.dumps(row,indent=2)+'\n')
        rows.append(row);(args.output/'validation.json').write_text(json.dumps(rows,indent=2)+'\n')
        print(entry['id'],row['status'],row.get('simplified_reference_wsc',row.get('error')),flush=True)
    return any(r['status']!='validated' for r in rows)


if __name__=='__main__':raise SystemExit(main())
