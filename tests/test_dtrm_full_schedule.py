from pathlib import Path
import yaml
from experiments.dtrm_full_schedule import local_specs,cohort
from experiments.validate_dtrm_policy_exports import export_text
from src.research.model import Atom,Catalogue,Rule
from src.research.parser import parse


def plan():
    return yaml.safe_load((Path(__file__).resolve().parents[1]/'experiments/dtrm_integration_plan.yaml').read_text())


def entry(language='ABAC',group='mandatory_legacy'):
    return dict(id='d',language=language,group=group)


def test_full_quality_keeps_old_cap_and_native_baselines_in_their_grammars():
    p=plan();abac=list(local_specs(entry(),'full_quality',p))
    assert {r['method'] for r in abac}=={'bottomup','dtrm','legacy2_quality','author_xu'}
    oral=list(local_specs(entry('ORAL2','rebac_iyer_comparison'),'full_quality',p))
    assert len(oral)==10
    iyer=next(r for r in oral if r['method']=='iyer')
    assert iyer['language']=='PATH' and iyer['path_length']==4
    assert all(r['language']=='ORAL2' for r in oral if r['method']!='iyer')


def test_complete_log_grid_does_not_make_unseen_permissions_negative():
    rows=list(local_specs(entry(),'full_logs',plan()))
    assert len(rows)==4*10*5
    assert {r['completeness'] for r in rows}=={.6,.7,.8,.9,1.}
    assert all(r['negative_fraction']==0 and r['label_noise']==0 for r in rows)


def test_dynamic_all_arms_and_legacy_cap_are_preserved():
    rows=list(local_specs(entry(),'full_dynamic',plan()))
    assert len(rows)==3*10*(2*8+2)
    legacy=[r for r in rows if r['method']=='legacy2']
    assert len(legacy)==3*10*2 and all(r['backend']=='bottomup' for r in legacy)


def test_ofat_changes_only_one_knob_and_keeps_baseline_paths_distinct():
    p=plan();rows=list(local_specs(entry('ORAL2','rebac_oral_full'),'dynamic_robustness',p))
    assert {r['method'] for r in rows}=={'incremental','incremental_ewm','incremental_compact'}
    for row in rows:
        changed=sum(row[key]!=value for key,value in [('top_k',10),('ttl',2),('edge_fraction',.05)])
        assert changed==1
    static=list(local_specs(entry('ORAL2','rebac_oral_full'),'static_robustness',p))
    for row in static:
        changed=sum(row[key]!=value for key,value in [('negative_fraction',0.),('label_noise',0.),
                                                     ('path_length',3),('constraint_limit',6)])
        assert changed in {0,1}
    assert {r['track'] for r in static if r['path_length']!=3 or r['constraint_limit']!=6}=={'full_acl'}


def test_native_catalogue_export_keeps_required_class_end_marker(tmp_path):
    nodes={'p':{'id':'p','__type__':'Person','team':'t'},'t':{'id':'t','__type__':'Team'}}
    c=Catalogue({'p':nodes['p']},{'t':nodes['t']},('read',),nodes,
        {'Person':{'fields':{'team':('Team','one')}},'Team':{'fields':{}}},'ORAL2')
    rule=Rule((Atom('subject','__type__','isa',('Person',)),
               Atom('resource','__type__','isa',('Team',))),frozenset({'read'}),'ORAL2')
    text=export_text(c,[rule])
    assert text.index('class(')<text.index('#endofclassmodel')<text.index('object(')
    path=tmp_path/'public.abac_txt';path.write_text(text)
    assert parse(path).catalogue.nodes==nodes
    assert cohort(dict(source_replica=0))=='development_or_single_source'
    assert cohort(dict(source_replica=4))=='confirmation_supplied_population'
