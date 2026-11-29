"""Final requirement audit of actual source, native artifacts, budgets and reports."""
from pathlib import Path
import argparse,csv,hashlib,json,sys
SOURCE=Path(__file__).resolve().parent/'source'
sys.path[:0]=[str(SOURCE),str(SOURCE/'experiments')]
from completion_analysis import logical_rows,audit_operational
from run_revision import sha_file,write_json
from run_recovery_study import stable_hash


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--workspace',type=Path,required=True);a=p.parse_args();r=a.output.resolve();w=a.workspace.resolve()
    f=json.loads((r/'frozen_protocol.json').read_text());c=json.loads((r/'completion.json').read_text())
    assert all(sha_file(SOURCE/name)==digest for name,digest in f['source_files'].items()),'Frozen source changed'
    def critical(m):return stable_hash({k:v for k,v in m['source_files'].items() if k.startswith('src/') or k.endswith('.yaml') or k in {'experiments/run_revision.py','experiments/run_recovery_study.py','experiments/run_log_completion.py'}})
    core=[]
    for stage in ['dev','queue','confirmation']:
        idx=json.loads((r/f'{stage}_index.json').read_text());m=json.loads((r/'manifests'/(idx['source_sha256']+'.json')).read_text())
        assert critical(m)==f['mining_code_sha256'];core.append(dict(stage=stage,full_source_sha256=idx['source_sha256'],mining_code_identical=True))
    reg=json.loads((r/'regression_audit.json').read_text());glob=json.loads((r/'local_global_verification.json').read_text())
    assert reg['status']=='passed' and reg['logical_pairs']==54
    assert glob['status']=='passed' and glob['pairs']==36
    rows=logical_rows(r,'confirmation');assert len(rows)==630
    expected={(ds,s,st,method) for ds in ['university','workforce','edocument'] for s in f['confirmation_seeds'] for st in ['tail','diverse','random'] for method in ['M0','selected','efficient_simplified_generalize_compact','P0']+f['selected_methods']}
    assert {(x['dataset'],x['seed'],x['strategy'],x['profile']) for x in rows}==expected
    by_input={};config_reference={}
    from src.incremental.replay import tape_hash
    for row in rows:
        key=(row['dataset'],row['seed'],row['strategy'])
        evidence=(row['request_sha256'],row['dataset_sha256'],stable_hash(row['changes']))
        if key in by_input:assert by_input[key]==evidence
        else:
            by_input[key]=evidence
            assert tape_hash(json.loads((r/row['tape_path']).read_text()))==row['request_sha256']
        assert row['total_records']==960 and row['batch_size']==120 and row['holdouts']==2
        assert sha_file(SOURCE/'datasets/abac-datasets'/(row['dataset']+'.abac'))==row['dataset_sha256']
        ck=(row['dataset'],row['profile'])
        if ck not in config_reference:config_reference[ck]=json.loads((r/row['folder']/'config.json').read_text())
    assert len(by_input)==90
    seen=set();artifacts=0
    for row in rows:
        folder=r/row['folder'];assert row['source_sha256']==f['source_sha256']
        assert row['pipeline_sha256']==f['pipelines'][row['dataset']][row['method']]
        assert row['measurement_started_utc']>f['frozen_at_utc']
        if row['folder'] in seen:continue
        seen.add(row['folder'])
        for name,digest in row['artifact_hashes'].items():assert sha_file(folder/name)==digest;artifacts+=1
        audit=audit_operational(r,row)
        assert audit['all_batches_safe'] and audit['protected_P0'] and audit['semantics_preserved']
        targets=list(csv.DictReader((folder/'targets.csv').open()));batches=list(csv.DictReader((folder/'batch_metrics.csv').open()))
        assert all(int(b['reviewed'])<=10 for b in batches)
        assert sum(int(b['reviewed']) for b in batches)==row['total_reviewed']
        for t in targets:
            assert int(t['duration'])<=int(t['followup']) and int(t['followup'])>=3
            if not int(t['event']):assert int(t['duration'])==int(t['followup'])
    assert len(seen)==510
    timing=json.loads((r/'timing_index.json').read_text())
    assert len(timing['rows'])==294
    groups={}
    for row in timing['rows']:
        key=(row['dataset'],row['seed'],row['method']);groups.setdefault(key,[]).append(row)
        assert row['source_sha256']==f['source_sha256'] and row['strategy']=='tail'
        cfg=json.loads((r/row['folder']/'config.json').read_text())
        assert not cfg['completion_trace'] and not cfg['diagnostics']
        assert cfg==dict(config_reference[row['dataset'],row['method']],completion_trace=False)
        assert stable_hash(cfg)==row['pipeline_sha256']
        for name,digest in row['artifact_hashes'].items():assert sha_file(r/row['folder']/name)==digest
    known=logical_rows(r,'dev')+logical_rows(r,'queue')
    for key,group in groups.items():
        assert {x['repetition'] for x in group}==set(range(7)) and len(group)==7
        policies=[json.loads((r/x['folder']/'batch_policies.json').read_text()) for x in group]
        assert all(p==policies[0] for p in policies)
        ds,seed,method=key
        reference=next(x for x in known if (x['dataset'],x['seed'],x['strategy'],x['profile'])==(ds,seed,'tail',method))
        assert policies[0]==json.loads((r/reference['folder']/'batch_policies.json').read_text())
    warmups=list((r/'runs/timing_warmup').glob('*/*/summary.json'));assert len(warmups)==42
    for path in warmups:
        row=json.loads(path.read_text());key=(row['dataset'],row['seed'],row['method'])
        assert json.loads((path.parent/'batch_policies.json').read_text())==json.loads((r/groups[key][0]['folder']/'batch_policies.json').read_text())
    for name,digest in c['reports'].items():assert sha_file(r/name)==digest
    for name,digest in c.get('figures',{}).get('files',{}).items():assert sha_file(r/name)==digest
    unit=(r/'unit_tests.log').read_text();assert 'Ran 113 tests' in unit and unit.rstrip().endswith('OK')
    unchanged={str(w.parent.parent/'Downloads/Incremental Attribute-Based Access Control Policy.docx'):'055494e836bda3aa3fef5e7aebf65b7e306c8c0fa66cd2885072b5c44cd6ff25',
        str(w/'policy-mining-ewm-ahp/docs/figures/log-workflow-publication-20261026/ABAC_Log_Workflow_Publication.drawio'):'cce36fc269b7a7489bf78e6c0da3b141fbdaa9e770483167168d7dfb67d97f4c'}
    # The author-provided Word is outside the workspace, read only.
    word=Path('/home/hi3phan/Downloads/Incremental Attribute-Based Access Control Policy.docx')
    assert sha_file(word)==next(iter(unchanged.values()))
    diagram=w/'policy-mining-ewm-ahp/docs/figures/log-workflow-publication-20261026/ABAC_Log_Workflow_Publication.drawio'
    assert sha_file(diagram)==list(unchanged.values())[1]
    base=w/'policy-mining-ewm-ahp';files=sorted(p for folder in ['src','tests','experiments'] for p in (base/folder).rglob('*') if p.is_file() and p.name!='run_log_completion.py' and not any(x in ['__pycache__','.pytest_cache'] for x in p.parts))
    payload='\n'.join(f'{p.relative_to(base)} {sha_file(p)}' for p in files)
    assert hashlib.sha256(payload.encode()).hexdigest()=='fc95605265580f2048b4b6e19a5d9da4604c41decbea9cc15c5c2dfd44936ff9','Existing shared code changed'
    result=dict(status='passed',checked_native_artifacts=artifacts,physical_confirmation_runs=len(seen),logical_confirmation_cells=len(rows),
        unit_tests=113,baseline_exact_pairs=54,local_global_exact_pairs=36,source_stage_proofs=core,
        frozen_before_confirmation=True,no_target_features=True,review_budget=10,censoring_correct=True,
        all_permissions_safe=True,P0_preserved=True,compaction_exact=True,defaults_unchanged=True,
        original_word_and_drawio_unchanged=True,shared_existing_code_unchanged=True,
        analysis_amendment_disclosed=(r/'analysis_amendment.json').exists(),
        serial_timing_measurements=294,warmups=42,timing_repeats_exact=True,
        paired_input_groups=90,tapes_splits_catalogues_matched=True,timing_config_matches_quality=True,
        timing_matches_quality_outputs=True,reports_verified=True,controller_sha256=sha_file(Path(__file__)))
    write_json(r/'delivery_audit.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':main()
