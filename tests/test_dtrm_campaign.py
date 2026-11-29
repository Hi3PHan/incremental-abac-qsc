import yaml
from pathlib import Path
from experiments.analyze_research import paired,paired_backends
from experiments.run_dtrm_campaign import specifications


def test_locked_pilot_has_two_backends_and_all_384_combinations():
    root=Path(__file__).resolve().parents[1]
    config=yaml.safe_load((root/'experiments/dtrm_integration_plan.yaml').read_text())
    validation=Path('/home/hi3phan/Data/NCKH/policy-mining-ewm-ahp/outputs/research/source_validation')
    # Production gates are exercised by the campaign. Here the arithmetic and
    # contrasts must not accidentally overwrite one backend with another.
    from unittest.mock import patch
    import experiments.run_dtrm_campaign as campaign
    corpus=[dict(id=i,path='x',sha256='s',family='f',group='g')
            for i in config['dynamic_pilot']['abac_ids']+config['dynamic_pilot']['oral_ids']]
    with patch.object(campaign,'entries',return_value=corpus),patch.object(campaign,'sha',return_value='hash'),\
         patch.object(campaign.Path,'read_text',return_value='{"status":"validated","semantic_sha256":"sem","language":"ABAC"}'),\
         patch.object(campaign,'semantic_fingerprint',return_value='sem'):
        rows=specifications(config,'pilot_dynamic',validation)
    assert len(rows)==384
    unique={(r['dataset'],r['backend'],r['track'],r['method'],r['scenario']) for r in rows}
    assert len(unique)==384


def test_paired_analysis_keeps_backends_separate():
    base=dict(dataset='d',track='dynamic_supervised',language='ABAC',seed=101,scenario='grant',
              status='completed',tape_sha256='t',family='f',group='g',f1=1.0)
    rows=[dict(base,backend=backend,method=method,total_algorithm_seconds=seconds)
          for backend,method,seconds in [('bottomup','recompute',4),('bottomup','incremental',3),
                                         ('dtrm','recompute',10),('dtrm','incremental',2)]]
    effects,missing=paired(rows)
    assert not missing
    assert {r['backend']:r['total_algorithm_seconds_difference'] for r in effects}=={'bottomup':-1,'dtrm':-8}


def test_quality_worker_retains_dtrm_insufficient_supervision_status(tmp_path):
    from experiments.research_worker import quality
    from src.research.model import Atom,Catalogue,Dataset,Rule
    c=Catalogue({'u':{'uid':'u'}},{'r':{'rid':'r'}},('read',))
    ds=Dataset(c,(Rule((),frozenset({'read'})),),'source')
    result=quality(ds,dict(method='dtrm',backend='dtrm',track='incomplete_logs',seed=101,completeness=1.0),tmp_path)
    assert result['status']=='insufficient_supervision'
    assert (tmp_path/'rules.json').exists() and (tmp_path/'trees.json').exists()


def test_backend_comparison_requires_same_input_and_exact_recovery_for_wsc():
    base=dict(dataset='d',track='full_acl',language='ORAL2',seed=101,status='completed',
              source_sha256='source',family='f',group='g',fp=0,fn=0,f1=1.,wsc=20.,worker_wall_seconds=4.)
    rows=[dict(base,backend='bottomup',method='bottomup'),
          dict(base,backend='dtrm',method='dtrm',wsc=10.,worker_wall_seconds=2.),
          dict(base,backend='author_dtrm',method='author_dtrm',fn=1,f1=.9,wsc=5.)]
    effects,missing=paired_backends(rows)
    assert not missing
    by={r['contrast']:r for r in effects}
    assert by['bottomup -> dtrm']['wsc_difference']==-10.
    assert by['bottomup -> dtrm']['worker_wall_speedup']==2.
    assert 'wsc_difference' not in by['author_dtrm -> dtrm']
    rows[1]['source_sha256']='other_source'
    assert paired_backends(rows)==([],[])


def test_static_pairs_keep_legacy_cap_and_all_native_random_repeats():
    base=dict(dataset='d',track='full_acl',language='ABAC',seed=101,status='completed',
        source_sha256='s',family='f',group='g',fp=0,fn=0,f1=1.,wsc=20.,code_sha256='v2')
    rows=[dict(base,backend='bottomup',method='bottomup'),
          dict(base,backend='bottomup',method='legacy2_quality',ablation='legacy_2_plus_2'),
          dict(base,backend='dtrm',method='dtrm',wsc=10.)]
    rows += [dict(base,backend='author_dtrm',method='author_dtrm',seed=seed) for seed in [101,307,809]]
    effects,missing=paired_backends(rows)
    assert not missing and len(effects)==5
    native=[r for r in effects if r['contrast']=='author_dtrm -> dtrm']
    assert len(native)==3 and sum(r['deterministic_anchor_reused'] for r in native)==2
    assert all(r['deterministic_anchor_seed']==101 for r in native)
    rows[-1]['code_sha256']='v1'
    assert len(paired_backends(rows)[0])==4


def test_insufficient_supervision_is_an_evaluated_outcome_not_an_excluded_failure():
    from experiments.analyze_research import EVALUATED_STATUSES
    base=dict(dataset='d',track='incomplete_logs',language='ABAC',seed=101,
        source_sha256='s',family='f',group='g',fp=0,fn=10,f1=0.,wsc=0.)
    effects,missing=paired_backends([dict(base,backend='bottomup',method='bottomup',status='completed'),
        dict(base,backend='dtrm',method='dtrm',status='insufficient_supervision')])
    assert 'insufficient_supervision' in EVALUATED_STATUSES
    assert not missing and effects[0]['f1_difference']==0
    assert 'wsc_difference' not in effects[0]


def test_review_acceptance_requires_confirmation_quality_and_strict_review_reduction():
    from experiments.analyze_research import review_acceptance
    base=dict(cohort='confirmation_supplied_population',track='dynamic_review',
        contrast='incremental -> incremental_ewm',effects={
            'mean_batch_f1_difference':{'bootstrap_95':[0,0]},
            'total_review_calls_difference':{'bootstrap_95':[0,0]}})
    assert not review_acceptance([base])[0]['supports_review_improvement']
    improved=dict(base,effects={'mean_batch_f1_difference':{'bootstrap_95':[-.004,0]},
        'total_review_calls_difference':{'bootstrap_95':[-4,-1]}})
    assert review_acceptance([improved])[0]['supports_review_improvement']
    inferior=dict(improved,effects={'mean_batch_f1_difference':{'bootstrap_95':[-.006,0]},
        'total_review_calls_difference':{'bootstrap_95':[-4,-1]}})
    assert not review_acceptance([inferior])[0]['supports_review_improvement']
    assert review_acceptance([dict(improved,cohort='development_or_single_source')])==[]


def test_dynamic_legacy_ablation_is_a_contrast_and_duplicate_inputs_are_rejected():
    import pytest
    base=dict(dataset='d',track='dynamic_supervised',language='ABAC',backend='bottomup',
        seed=101,scenario='grant',status='completed',tape_sha256='t',family='f',group='g',f1=1.)
    old=dict(base,method='legacy2',variant='legacy_2_plus_2',f1=.8)
    new=dict(base,method='incremental',variant='bottomup_project_extension')
    effects,missing=paired([old,new])
    assert not missing and len(effects)==1 and effects[0]['contrast']=='legacy2 -> incremental'
    assert effects[0]['f1_difference']==pytest.approx(.2)
    with pytest.raises(ValueError,match='duplicate dynamic method'):paired([old,new,new])
