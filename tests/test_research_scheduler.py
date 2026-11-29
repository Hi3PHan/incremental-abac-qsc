import json
from pathlib import Path

from experiments.run_research import algorithm_fingerprint,compatible_runs,input_key,summary_record
from experiments.analyze_research import describe,paired
from experiments.continue_research_campaign import decision


def test_reuse_requires_identical_inputs_and_algorithm(tmp_path):
    folder=tmp_path/'quality';(folder/'manifests').mkdir(parents=True)
    spec=dict(dataset='d',seed=101,source_sha256='source',method='bottomup',job_id='old',code_sha256='controller-a')
    manifest=dict(code_sha256='controller-a',algorithm_sha256='algorithm-a',jobs=[spec])
    (folder/'manifests/a.json').write_text(json.dumps(manifest))
    assert input_key(spec)==input_key(dict(spec,code_sha256='controller-b',job_id='new',algorithm_sha256='algorithm-a'))
    assert input_key(spec)!=input_key(dict(spec,seed=307))
    assert input_key(spec)!=input_key(dict(spec,source_sha256='changed'))
    assert compatible_runs([tmp_path],'algorithm-a')[input_key(spec)]==[folder/'jobs/old']
    assert not compatible_runs([tmp_path],'algorithm-b')


def test_worker_change_invalidates_algorithm_hash_but_controller_does_not(tmp_path,monkeypatch):
    import experiments.run_research as scheduler
    monkeypatch.setattr(scheduler,'ROOT',tmp_path)
    for name in ['experiments/research_worker.py','src/incremental/weighting.py','src/incremental/candidates.py','src/abac_parser.py']:
        p=tmp_path/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('original')
    original=algorithm_fingerprint()
    (tmp_path/'experiments/run_research.py').write_text('controller checkpoint change')
    assert algorithm_fingerprint()==original
    (tmp_path/'experiments/research_worker.py').write_text('changed labels or evaluation')
    assert algorithm_fingerprint()!=original


def test_confidence_interval_uses_populations_not_duplicate_seed_rows():
    rows=[dict(source_replica=p,f1=value) for p,value in [(0,0),(1,1)] for _ in range(10)]
    result=describe(rows,'f1')
    assert result['source_populations']==2 and result['observations']==20
    assert result['mean']==.5 and result['bootstrap_95']==[0,1]


def test_paired_sensitivity_keeps_each_path_bound_separate():
    base=dict(dataset='d',track='dynamic_supervised',language='PATH',seed=101,
              scenario='edges',family='workforce',group='oral',status='completed',
              tape_sha256='same-inputs',f1=1.0)
    rows=[dict(base,method=method,path_length=length,
               total_algorithm_seconds=time)
          for length,before,after in [(2,10,5),(4,100,90)]
          for method,time in [('recompute',before),('incremental',after)]]
    effects,missing=paired(rows)
    assert missing==[] and len(effects)==2
    assert {e['path_length']:e['total_algorithm_seconds_difference'] for e in effects}=={2:-5,4:-10}


def test_pairs_never_cross_noise_or_evidence_settings():
    base=dict(dataset='d',track='dynamic_review',language='ORAL',seed=101,
              scenario='grant',family='workforce',group='oral',status='completed',
              tape_sha256='same-inputs',f1=1.0)
    effects,missing=paired([dict(base,method='recompute',label_noise=0),
                           dict(base,method='incremental',label_noise=.05)])
    assert effects==[] and missing==[]


def test_campaign_summary_keeps_measurements_and_raw_artifact_unchanged(tmp_path):
    raw=dict(job_id='job',f1=.9,wsc=123,per_rule_wsc=[12,111],
             ranking_details={'queue':[1,2]},review_trace=[{'decision':'reject'}],
             failure_kind='representation_budget',heldout={'recall':.8})
    index=summary_record(raw,tmp_path/'job')
    assert index['f1']==.9 and index['wsc']==123 and index['heldout']=={'recall':.8}
    assert index['failure_kind']=='representation_budget'
    assert index['artifact_folder']==str(tmp_path/'job')
    assert 'per_rule_wsc' not in index and 'ranking_details' not in index and 'review_trace' not in index
    assert raw['per_rule_wsc']==[12,111] and raw['ranking_details']['queue']==[1,2]


def test_serial_continuation_never_crosses_algorithm_or_gate_failures():
    assert decision('running','old','old','algo','algo')=='wait'
    assert decision('code_changed_checkpoint','old','old','algo','algo')=='resume'
    assert decision('code_changed_checkpoint','old','old','algo','changed')=='algorithm_changed'
    assert decision('pilot_gate_failed','old','old','algo','algo')=='gate_failed'
    assert decision('running','new','old','algo','algo')=='another_controller_started'
