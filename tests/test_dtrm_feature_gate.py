from unittest.mock import patch
import pytest
import experiments.validate_dtrm_features as validator
from src.research.model import Catalogue,Dataset


def optional_fixture(tmp_path,value='0'):
    nodes={'a':{'id':'a','__type__':'Person','team':'t'},
           'b':{'id':'b','__type__':'Person','team':None},
           't':{'id':'t','__type__':'Team'},
           'x':{'id':'x','__type__':'Document','team':'t'}}
    catalogue=Catalogue({k:nodes[k] for k in ['a','b']},{'x':nodes['x']},('read',),nodes,
        {'Person':{'fields':{'team':('Team','optional')}},'Team':{'fields':{}},
         'Document':{'fields':{'team':('Team','one')}}},'ORAL2')
    data=tmp_path/'learning/research_1/research_1_0';data.mkdir(parents=True)
    path=data/'research_1_0_attributeList_Person-Document_0.csv'
    path.write_text('a,x,OPTIONALsub<team.id in {t}>:1,<team.id = team.id>:1\n'
                    f'b,x,OPTIONALsub<team.id in {{t}}>:{value},<team.id = team.id>:0\n')
    return Dataset(catalogue,(),'source')


def test_native_optional_metadata_keeps_absence_and_constraint_semantics(tmp_path):
    dataset=optional_fixture(tmp_path)
    with patch.object(validator,'parse',return_value=dataset):
        result=validator.compare(dict(id='fixture',path='unused'),tmp_path)
    assert result['status']=='matched'
    assert result['partitions'][0]['native_active']==2
    assert not result['partitions'][0]['semantic_errors']


def test_unknown_native_feature_values_are_not_coerced_to_boolean(tmp_path):
    dataset=optional_fixture(tmp_path,'2')
    with patch.object(validator,'parse',return_value=dataset),pytest.raises(ValueError,match='unknown feature value'):
        validator.compare(dict(id='fixture',path='unused'),tmp_path)
