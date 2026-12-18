"""Compare the public Python feature compiler against fixed native CSV columns."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.research.evaluate import Evaluator
from src.research.dtrm_features import generate_partition_features
from src.research.parser import parse,static_atoms,constraints
from experiments.validate_research_sources import entries


def compare(entry,folder):
    ds=parse(ROOT/entry['path'],allow_source_repairs=True);e=Evaluator(ds.catalogue)
    reports=[]
    for file in sorted((folder/'learning/research_1/research_1_0').glob('*attributeList*_0.csv')):
        prefix=file.name.removesuffix('_0.csv');pair=prefix.split('attributeList_',1)[1]
        st,rt=pair.split('-',1)
        own=generate_partition_features(e,st,rt)
        native={};errors=[];domain=0;parsed_tokens={}
        for part in sorted(file.parent.glob(prefix+'_*.csv')):
            with part.open(newline='') as stream:
                for row in csv.reader(stream):
                    s,r=row[:2];index=e.ui[s]*len(e.resources)+e.ri[r];bit=1<<index;domain|=bit
                    for item in row[2:]:
                        token,value=item.rsplit(':',1)
                        if value not in {'0','1'}:raise ValueError(f'unknown feature value: {value}')
                        if token not in parsed_tokens:
                            # Release metadata marks nullable unary paths with
                            # OPTIONAL; it is not part of the atomic expression.
                            expression=token.removeprefix('OPTIONAL')
                            if expression.startswith('sub<'):
                                atom=static_atoms(expression[4:-1],'subject',ds.catalogue,st)[0]
                            elif expression.startswith('res<'):
                                atom=static_atoms(expression[4:-1],'resource',ds.catalogue,rt)[0]
                            else:atom=constraints(expression[1:-1],True)[0]
                            key=None if atom.side!='constraint' and atom.path=='id' else atom.key
                            parsed_tokens[token]=key
                            if key is not None and key not in native:native[key]=[atom,0]
                        key=parsed_tokens[token]
                        if key is not None and value=='1':native[key][1]|=bit
        native_active={key:a for key,(a,bits) in native.items() if bits not in {0,domain}}
        own_active={a.key:a for a in own if e.atom_pairs(a)&domain not in {0,domain}}
        for key,(atom,bits) in native.items():
            if e.atom_pairs(atom)&domain!=bits:errors.append(dict(atom=repr(key),kind='feature_semantics_disagreement'))
        reports.append(dict(partition=(st,rt),native_active=len(native_active),python_active=len(own_active),
            missing=[repr(k) for k in sorted(native_active.keys()-own_active.keys())],
            extra=[repr(k) for k in sorted(own_active.keys()-native_active.keys())],semantic_errors=errors))
    return dict(dataset=entry['id'],status='matched' if reports and all(not r['missing'] and not r['extra'] and not r['semantic_errors'] for r in reports) else 'fidelity_gap',partitions=reports)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--audit',type=Path,default=ROOT/'outputs/research/dtrm_audit')
    ap.add_argument('--output',type=Path,default=ROOT/'outputs/research/dtrm_feature_validation.json');args=ap.parse_args()
    corpus={e['id']:e for e in entries()};rows=[]
    manifest=json.loads((args.audit/'manifest.json').read_text())
    expected=[s for s in manifest['jobs'] if s['stage']=='features']
    if not expected:raise ValueError('audit manifest has no expected feature gates')
    for spec in expected:
        folder=args.audit/'features'/spec['dataset']
        if not (folder/'result.json').exists():
            rows.append(dict(dataset=spec['dataset'],status='missing_feature_artifact'));continue
        result=json.loads((folder/'result.json').read_text())
        if result['status']!='completed':
            rows.append(dict(dataset=spec['dataset'],status='failed_feature_artifact',source_status=result['status']));continue
        if result.get('code_sha256')!=manifest['code_sha256']:
            raise ValueError('feature generation fingerprint disagrees with audit manifest')
        for name,digest in result['feature_files'].items():
            if hashlib.sha256((folder/name).read_bytes()).hexdigest()!=digest:
                raise ValueError('fixed native feature artifact changed')
        try:row=compare(corpus[folder.name],folder)
        except Exception as exc:row=dict(dataset=spec['dataset'],status='validation_error',error=f'{type(exc).__name__}: {exc}')
        rows.append(row);print(row['dataset'],row['status'],flush=True)
        args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(rows,indent=2)+'\n')
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(rows,indent=2)+'\n')
    return any(r['status']!='matched' for r in rows)


if __name__=='__main__':raise SystemExit(main())
