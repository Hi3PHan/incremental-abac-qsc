"""Separate schema-preserving synthetic-population sensitivity, not transfer."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from datetime import datetime, timezone
import argparse
import hashlib
from pathlib import Path
import random
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.evaluate_json_followup import run_task, pooled
from src.incremental.json_mining import materialize, read_document, write_json
from src.incremental.json_semantics import digest

POPULATIONS=[202610241,202610242]
REQUEST_SEEDS=[42,7]


def population(catalogue, seed):
    """Uses public catalogue only; no reference rules, hidden groups or labels."""
    result=deepcopy(catalogue);rng=random.Random(seed)
    mapping={old:f'p{seed}_s{i:04d}' for i,old in enumerate(sorted(result['subjects']))}
    mapping.update({old:f'p{seed}_o{i:04d}' for i,old in enumerate(sorted(result['objects']))})
    def remap(value):
        if isinstance(value,dict): return {k:remap(v) for k,v in value.items()}
        if isinstance(value,list): return [remap(v) for v in value]
        return mapping.get(value,value) if isinstance(value,str) else value
    result['subjects']={mapping[k]:remap(v) for k,v in result['subjects'].items()}
    result['objects']={mapping[k]:remap(v) for k,v in result['objects'].items()}
    subjects=list(result['subjects'].values());rng.shuffle(subjects)
    for i,attrs in enumerate(subjects):
        courses=[['course0'],['course1'],['course0','course1']][i%3]
        for field in ['teaches','taking','completed','registered_courses']:
            if field in attrs: attrs[field]=list(courses)
    # Stratify by public resource type to avoid losing a whole rare type.
    groups={}
    for attrs in result['objects'].values():groups.setdefault(attrs['type'],[]).append(attrs)
    for group in groups.values():
        rng.shuffle(group)
        for i,attrs in enumerate(group):
            attrs['course']='course0' if i%2==0 else 'course1'
            attrs['department']='engineering' if i%2==0 else 'other_department'
    result['provenance']='synthetic_catalogue_perturbation'
    result['population_seed']=seed
    result['population_recipe']='new IDs with remapped references; public-type-stratified course/department; 3 subject membership patterns'
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--campaign',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--jobs',type=int,default=2)
    a=p.parse_args();root=a.output
    if root.exists():raise ValueError('new sensitivity directory required')
    selection=read_document(a.campaign/'selection.json')
    profiles=['p0','baseline','evidence-v2',*selection['selected']]
    write_json(root/'protocol.json',dict(created_utc=datetime.now(timezone.utc).isoformat(),
        population_seeds=POPULATIONS,request_seeds=REQUEST_SEEDS,profiles=profiles,
        chosen_from='development selection only; no confirmation outcomes used',
        selection_sha256=hashlib.sha256((a.campaign/'selection.json').read_bytes()).hexdigest(),
        generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        scope='separate synthetic catalogue sensitivity; rerun from P0, not policy transfer',
        batches=8,requests=120,review_top_k=10))
    reference=read_document(a.campaign/'reference_policy.json')
    original=read_document(a.campaign/'catalogue.json')
    all_rows=[];checks=[]
    for pop_seed in POPULATIONS:
        folder=root/f'population_{pop_seed}'
        catalogue=population(original,pop_seed)
        coverage,contexts,verification=materialize(reference['rules'],reference['constraints'],catalogue)
        write_json(folder/'catalogue.json',catalogue);write_json(folder/'verification.json',verification)
        if verification['issues']:
            write_json(root/'blocked.json',dict(population_seed=pop_seed,reason='unresolved semantics',
                issues=verification['issues']))
            raise RuntimeError('catalogue has unresolved semantics; no mining performed for invalid population')
        checks.append(dict(population_seed=pop_seed,queries=verification['queries'],issues=0,
            courses=sorted({o['course'] for o in catalogue['objects'].values()}),
            object_departments=sorted({o['department'] for o in catalogue['objects'].values()})))
        data=dict(rules=reference['rules'],constraints=reference['constraints'],catalogue=catalogue,
            coverage=coverage,contexts=contexts,preprocessing_seconds=None,catalogue_sha256=digest(catalogue))
        tasks=[(data,s,profiles,8,120,str(folder)) for s in REQUEST_SEEDS]
        with ProcessPoolExecutor(max_workers=a.jobs) as executor:
            rows=[dict(r,population_seed=pop_seed) for rs in executor.map(run_task,tasks) for r in rs]
        all_rows.extend(rows);write_json(folder/'results.json',rows)
    write_json(root/'results.json',all_rows);write_json(root/'checks.json',checks)
    lines=['# Khảo sát catalogue mô phỏng đa dạng hơn','',
        'Hai quần thể biến đổi từ schema/catalogue công khai; không phải hai nguồn nghiệp vụ độc lập hoặc policy transfer.',
        '', '| Population | Profile | Precision | Target đủ | Quyền phục hồi | Review |',
        '|---|---|---:|---:|---:|---:|']
    for pop in POPULATIONS:
        for profile in profiles:
            s=pooled([r for r in all_rows if r['population_seed']==pop and r['profile']==profile])
            precision='—' if s['review_precision'] is None else f"{s['review_precision']:.2%}"
            lines.append(f"| {pop} | {profile} | {precision} | {s['recovered']}/{s['targets']} | {s['permission_recovery_rate']:.2%} | {s['reviewed']} |")
    (root/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    print('CATALOGUE_SENSITIVITY_COMPLETE',flush=True)


if __name__=='__main__':main()
