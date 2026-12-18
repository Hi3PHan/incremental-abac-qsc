import gzip
import hashlib
import json
from pathlib import Path
import pytest
import yaml
import experiments.run_dtrm_full_campaign as campaign
from experiments.dtrm_full_schedule import preview
from experiments.validate_research_sources import entries


def plan():
    return yaml.safe_load((Path(__file__).resolve().parents[1]/'experiments/dtrm_integration_plan.yaml').read_text())


def test_full_scope_preserves_all_versions_seeds_and_sensitivity_rows():
    scope=preview(entries(),plan())
    assert scope['datasets']==190
    assert scope['stage_jobs']==dict(full_quality=1460,full_logs=25750,full_dynamic=159300,
                                    static_robustness=20080,dynamic_robustness=282600)
    assert scope['total_jobs']==489190 and scope['status']=='schedule_preview_not_frozen'


def test_tree_storage_is_lossless_and_can_resume_without_duplicate_entries(tmp_path):
    original=b'{"tree":[0,1,2]}'*1000
    path=tmp_path/'batch_artifacts/1/trees.json';path.parent.mkdir(parents=True);path.write_bytes(original)
    campaign.pack_trees(tmp_path)
    assert not path.exists()
    packed=path.with_suffix('.json.gz')
    assert gzip.decompress(packed.read_bytes())==original
    metadata=json.loads((tmp_path/'storage.json').read_text())
    assert metadata['files'][0]['uncompressed_sha256']==hashlib.sha256(original).hexdigest()
    # Recover the window after index persistence but before original unlink.
    path.write_bytes(original);campaign.pack_trees(tmp_path)
    assert len(json.loads((tmp_path/'storage.json').read_text())['files'])==1


def fixture_index(tmp_path,monkeypatch):
    monkeypatch.setattr(campaign,'fingerprint',lambda:'code')
    monkeypatch.setattr(campaign,'algorithm_fingerprint',lambda:'algorithm')
    monkeypatch.setattr(campaign,'controller_hash',lambda:'controller')
    monkeypatch.setattr(campaign,'native_software_hash',lambda:'software')
    entry=dict(id='d',path='source',sha256='s',family='f',group='mandatory_legacy')
    return campaign.freeze(tmp_path,[entry],plan(),{'d':dict(language='ABAC',gate_sha256='gate')},{'status':'passed'})


def test_freeze_rejects_different_existing_campaign(tmp_path,monkeypatch):
    fixture_index(tmp_path,monkeypatch)
    monkeypatch.setattr(campaign,'fingerprint',lambda:'changed')
    with pytest.raises(ValueError,match='frozen shard differs'):fixture_index_after_change(tmp_path)


def fixture_index_after_change(tmp_path):
    entry=dict(id='d',path='source',sha256='s',family='f',group='mandatory_legacy')
    return campaign.freeze(tmp_path,[entry],plan(),{'d':dict(language='ABAC',gate_sha256='gate')},{'status':'passed'})


def test_resume_limit_applies_to_new_jobs_and_retains_failures(tmp_path,monkeypatch):
    index=fixture_index(tmp_path,monkeypatch);calls=[]
    def fake_process(command,folder,**kwargs):
        spec=json.loads((folder/'spec.json').read_text());calls.append(spec['job_id'])
        status='failed' if len(calls)==1 else 'completed'
        campaign.atomic_json(folder/'result.json',dict(spec,status=status,f1=1.))
        return dict(status=status,peak_rss_bytes=1,returncode=int(status=='failed'))
    monkeypatch.setattr(campaign,'run_process',fake_process)
    campaign.execute(index,tmp_path,['full_quality'],max_jobs=1,min_free_gib=0)
    campaign.execute(index,tmp_path,['full_quality'],max_jobs=1,min_free_gib=0)
    assert len(calls)==2 and len(set(calls))==2
    journal=tmp_path/'shards/full_quality/d/results.jsonl'
    records=campaign.journal_rows(journal)
    assert len(records)==2 and sorted(r['status'] for r in records.values())==['completed','failed']
    assert json.loads((tmp_path/'status.json').read_text())['full_scope']==index['total_jobs']


def test_execution_stops_on_changed_code_before_launching(tmp_path,monkeypatch):
    index=fixture_index(tmp_path,monkeypatch)
    monkeypatch.setattr(campaign,'fingerprint',lambda:'different')
    with pytest.raises(ValueError,match='implementation changed'):
        campaign.execute(index,tmp_path,['full_quality'],min_free_gib=0)
    assert not list(tmp_path.rglob('spec.json'))


def test_disk_checkpoint_keeps_entire_frozen_scope(tmp_path,monkeypatch):
    index=fixture_index(tmp_path,monkeypatch)
    assert not campaign.execute(index,tmp_path,['full_quality'],min_free_gib=10**9)
    assert json.loads((tmp_path/'status.json').read_text())['stage']=='checkpoint_disk_reserve'
    assert json.loads((tmp_path/'campaign.json').read_text())['total_jobs']==index['total_jobs']
