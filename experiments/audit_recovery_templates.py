"""Inventory independent-template candidates without treating replicas as templates."""
import json
from collections import Counter
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.research.parser import parse
from src.research.population_generator_v1 import digest,write_json
from src.research.log_adapter import file_hash


def main():
    registry=json.loads((ROOT/'datasets/benchmark_sources/research_registry.json').read_text())['datasets']
    rows=[]
    for family in ['eWorkforce','e-doc','healthcare','university','project-management','EMR']:
        candidates=[d for d in registry if d['family']==family and d['group']=='rebac_oral_full']
        entry=min(candidates,key=lambda d:(d['size_parameter'],d['source_replica'],d['id']))
        path=ROOT/entry['path']
        if file_hash(path)!=entry['sha256']:raise ValueError('benchmark source changed')
        dataset=parse(path,allow_source_repairs=True)
        rules=dataset.reference_rules
        profile=Counter((r.language,len([a for a in r.atoms if a.op!='isa']),
            tuple(sorted(a.op for a in r.atoms if a.side=='constraint')),len(r.actions)) for r in rules)
        rows.append(dict(family=family,source=entry['id'],path=str(path),source_sha256=file_hash(path),
            rules=len(rules),classes=len(dataset.catalogue.schema),
            full_template_sha256=digest(sorted(r.key for r in rules)),
            predicate_paths=sorted({(a.side,a.path,a.op,a.other_path) for r in rules for a in r.atoms if a.op!='isa'}),
            rule_profiles=[dict(profile=k,count=v) for k,v in sorted(profile.items())],repairs=dataset.repairs,
            status='candidate; structural/semantic independence needs documented review'))
    output=ROOT/'outputs/research/recovery_template_inventory_2026-10-10'
    write_json(output/'inventory.json',dict(templates=rows,replicas_counted_as_templates=False,
        distinct_raw_fingerprints=len({r['full_template_sha256'] for r in rows}),
        independence_established=False,author_baseline_fidelity_required=True))
    lines=['# Candidate policy templates — 10/10/2026','',
        'This inventory is preparation for the conditional journal expansion. Distinct raw fingerprints alone do not prove independent policy semantics. Replicas and size changes are not counted as additional templates.','',
        '| Family | Rules | Classes | Source repairs |','|---|---:|---:|---:|']
    lines.extend(f'| {r["family"]} | {r["rules"]} | {r["classes"]} | {len(r["repairs"])} |' for r in rows)
    (output/'report.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(candidates=len(rows),distinct_raw_fingerprints=len({r['full_template_sha256'] for r in rows}))))


if __name__=='__main__':main()
