"""Independent read-only delivery checks for the gated specialization pilot."""
import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path
import re
import sys

SOURCE=Path(__file__).resolve().parent/'source'
sys.path[:0]=[str(SOURCE),str(SOURCE/'experiments')]
from completion_analysis import rule,evaluation_catalog
from src.incremental.policy import SemanticCache
from run_revision import sha_file,write_json


def gz(path):
    with gzip.open(path,'rt') as stream:return json.load(stream)


def keys(value):
    if isinstance(value,dict):
        for name,item in value.items():
            yield name
            yield from keys(item)
    elif isinstance(value,list):
        for item in value:yield from keys(item)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args();out=a.output.resolve()
    protocol=json.loads((out/'pilot_protocol.json').read_text())
    m=json.loads((out/'manifest.json').read_text())
    assert m['source_sha256']==protocol['source_sha256']
    assert all(sha_file(SOURCE/name)==digest for name,digest in m['source_files'].items())
    preflight_manifest=out/'preflight_controller_repair/preflight_manifest.json'
    if preflight_manifest.exists():
        old=json.loads(preflight_manifest.read_text())
        changed=[name for name,digest in old['source_files'].items() if m['source_files'][name]!=digest]
        assert changed==['experiments/run_specialization_pilot.py'],changed
        assert json.loads((out/'preflight_source_parity.json').read_text())['all_engine_evaluator_tests_and_configs_identical']
    assert json.loads((out/'regression_audit.json').read_text())['logical_pairs']==54
    assert json.loads((out/'local_global_verification.json').read_text())['pairs']==36
    log=(out/'unit_tests.log').read_text();assert log.rstrip().endswith('OK')
    ntests=int(re.search(r'Ran (\d+) tests',log).group(1))
    index=json.loads((out/'historical_snapshot_index.json').read_text())
    assert index['source_sha256']==m['source_sha256'] and len(index['groups'])==36
    forbidden={'ground_truth','targets','target_id','activation','truth_permit','ground_truth_label'}
    counts=Counter();checked_files=0;outcomes=Counter()
    for group in index['groups']:
        folder=Path(group['folder']);assert group['source_sha256']==m['source_sha256']
        for name,digest in group['artifacts'].items():
            assert sha_file(folder/name)==digest,(folder,name)
            checked_files+=1
        inputs=gz(folder/'snapshot_input.json.gz')
        assert not (forbidden & set(keys(inputs))),('discovery input leakage',folder)
        replay=json.loads((folder/'replay_audit.json').read_text())
        assert replay['status']=='passed' and replay['new_feedback_queries']==0
        reference=gz(folder/'evaluation_reference.json.gz');users,objects=evaluation_catalog(reference)
        cache=SemanticCache();frames=gz(folder/'snapshot_pools.json.gz')
        assert len(frames)==8
        for frame in frames:
            profiles=frame['profiles'];base={c['candidate_id']:c for c in profiles['M0']['candidates']}
            expanded={c['candidate_id']:c for c in profiles['S']['candidates']}
            assert base.keys()<=expanded.keys()
            d=profiles['S']['generation'];assert d.get('specialization_proposals',0)<=128
            by_source=Counter(t['source'] for t in d.get('specialization_trace',[]))
            outcomes.update(t['outcome'] for t in d.get('specialization_trace',[]))
            assert all(n<=8 for n in by_source.values())
            assert sum(by_source.values())==d.get('specialization_proposals',0)
            signatures=set()
            for c in expanded.values():
                if c['kind']!='SPECIALIZE':continue
                child=rule(c['rule']);trace=d['ancestry'][c['candidate_id']]
                assert trace['parent'] in base
                parent=rule(base[trace['parent']]['rule'])
                sem=cache.rule(child,users,objects);parent_sem=cache.rule(parent,users,objects)
                assert sem<parent_sem
                assert child.subject_conditions and child.object_conditions
                assert not {'uid','rid','id'} & {k.lower() for k,_ in child.subject_conditions+child.object_conditions}
                assert len(c['source_subjects'])>=2
                signature=frozenset(sem);assert signature not in signatures;signatures.add(signature)
                counts['retained_specializations']+=1
            counts['snapshots']+=1
            counts['proposals']+=d.get('specialization_proposals',0)
    audit=json.loads((out/'historical_snapshot_audit.json').read_text())
    assert counts['snapshots']==288 and audit['generator_cells']==864
    if not audit['gate_passed']:
        assert json.loads((out/'pilot_skipped.json').read_text())['quality_cells']==0
        assert not list((out/'runs'/'pilot').glob('*/*/summary.json'))
        seeds=protocol['pilot_seeds']
        assert not [p for p in (out/'tapes').glob('*.json') if any(f'_s{s}_' in p.name for s in seeds)]
    else:
        quality=json.loads((out/'pilot_index.json').read_text())
        assert len(quality['rows'])==126 and quality['source_sha256']==m['source_sha256']
        inputs={}
        for row in quality['rows']:
            assert row['source_sha256']==m['source_sha256'] and row['status']=='completed'
            assert row['seed'] in protocol['pilot_seeds'] and row['batch_size']==120 and row['total_records']==960
            folder=out/row['folder']
            for name,digest in row['artifact_hashes'].items():assert sha_file(folder/name)==digest
            cfg=json.loads((folder/'config.json').read_text())
            assert cfg==protocol['configurations'][row['dataset']][row['profile']]
            batches=list(csv.DictReader((folder/'batch_metrics.csv').open()))
            assert len(batches)==8 and all(int(b['reviewed'])<=10 for b in batches)
            assert sum(int(b['reviewed']) for b in batches)==row['total_reviewed']
            operational=json.loads((folder/'offline_diagnostic.json').read_text())
            assert operational['all_batches_safe'] and operational['protected_P0'] and operational['semantics_preserved']
            identity=row['dataset'],row['seed'],row['strategy']
            evidence=(row['request_sha256'],row['dataset_sha256'],json.dumps(row['changes'],sort_keys=True))
            if identity in inputs:assert inputs[identity]==evidence
            else:inputs[identity]=evidence
        assert len(inputs)==54
        fresh=json.loads((out/'fresh_snapshot_audit.json').read_text())
        assert fresh['snapshots']==288 and fresh['generator_cells']==864
        counts['fresh_quality_cells']=126;counts['fresh_input_groups']=54
        counts['fresh_snapshots']=288;counts['fresh_generator_cells']=864
        if (out/'timing_index.json').exists():
            timed=json.loads((out/'timing_index.json').read_text())
            assert len(timed['rows'])==126 and timed['warmups']==18
            groups=Counter((r['dataset'],r['seed'],r['method']) for r in timed['rows'])
            assert len(groups)==18 and set(groups.values())=={7}
    protected=json.loads((out/'protected_inputs.json').read_text())
    assert all(sha_file(Path(name))==digest for name,digest in protected['files'].items())
    report=(out/'BAO_CAO_PILOT.md').read_text()
    for target in re.findall(r'\[[^\]]*\]\(([^)]+)\)',report):
        if not target.startswith(('http:','https:')):assert (out/target).exists(),target
    result=dict(status='passed',source_sha256=m['source_sha256'],unit_tests=ntests,
        baseline_pairs=54,local_global_pairs=36,checked_snapshot_artifacts=checked_files,
        **dict(counts),new_historical_feedback_queries=0,discovery_inputs_label_free=True,
        protected_inputs_unchanged=True,verifier_sha256=sha_file(Path(__file__)))
    write_json(out/'independent_delivery_audit.json',result)
    write_json(out/'mechanism_execution.json',dict(status='passed',historical_proposals=counts['proposals'],
        historical_retained_specializations=counts['retained_specializations'],proposal_outcomes=dict(outcomes),
        interpretation='Retained Sem differ from the M0 parents; this alone is not evidence of novel valid residual coverage. See historical_snapshot_audit.json.'))
    completion=json.loads((out/'completion.json').read_text())
    write_json(out/'study_manifest.json',dict(protocol='log-specialization-pilot-v1',
        source_sha256=m['source_sha256'],protocol_file='pilot_protocol.json',
        registry_file='seed_registry.json',reserved_pilot_seeds=protocol['pilot_seeds'],
        historical_seeds=protocol['historical_seeds'],profiles=protocol['profiles'],
        tested_domains=protocol['domains'],university='M0 regression control only',
        historical_snapshots=audit['snapshots'],generator_cells=audit['generator_cells'],
        new_quality_cells=completion['new_quality_cells'],validation_run=False,confirmation_run=False,
        engine_manifest_note='manifest.json/source archives retain inherited engine metadata; actual pilot cohorts/stages are defined by this manifest and pilot_protocol.json',
        preflight_repair_disclosed=(out/'preflight_repair.json').exists()))
    inventory={str(path.relative_to(out)):sha_file(path) for path in out.rglob('*')
               if path.is_file() and path.name!='final_artifact_inventory.json'}
    write_json(out/'final_artifact_inventory.json',dict(files=inventory,verifier_sha256=sha_file(Path(__file__))))
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
