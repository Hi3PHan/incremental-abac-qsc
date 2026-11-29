import hashlib
import json
from pathlib import Path
import subprocess
import sys

from tests.test_relational_log_ab import multihop_graph
from src.research.dtrm_rules import canonical_rule
from src.research.log_adapter import catalogue_document,file_hash
from src.research.model import Atom
from src.research.parser import parse
from src.research.relational_log import type_guards
from src.research.reporting import oral_catalogue_text,oral_rules_text


def test_separate_label_service_returns_only_requested_labels_and_rejects_wrong_graph(tmp_path):
    graph=multihop_graph();rule=canonical_rule([*type_guards(graph,'User','Document'),
        Atom('constraint','teams.projects.id','contains',other_path='project.id')],{'read'},'ORAL2')
    source=tmp_path/'source.oral';source.write_text(oral_catalogue_text(graph)+oral_rules_text([rule]))
    public_graph=parse(source).catalogue
    config=tmp_path/'query.json';out=tmp_path/'response'
    spec=dict(source=str(source),source_sha256=file_hash(source),
        graph_semantic_sha256=hashlib.sha256(json.dumps(catalogue_document(public_graph),sort_keys=True).encode()).hexdigest(),
        requests=[['u1','d1','read'],['u1','d2','read']],output=str(out))
    config.write_text(json.dumps(spec));root=Path(__file__).resolve().parents[1]
    command=[sys.executable,str(root/'experiments/run_relational_label_budget.py'),'--oracle',str(config)]
    result=subprocess.run(command,capture_output=True,text=True)
    assert result.returncode==0,result.stderr
    response=json.loads((out/'labels.json').read_text())
    assert [r['request'] for r in response]==spec['requests']
    assert [r['label'] for r in response]==['PERMIT','DENY']
    audit=json.loads((out/'access_audit.json').read_text())
    assert audit['only_requested_labels_returned'] and audit['blocked_reads']==[]
    spec['graph_semantic_sha256']='wrong';spec['output']=str(tmp_path/'bad_response');config.write_text(json.dumps(spec))
    result=subprocess.run(command,capture_output=True,text=True)
    assert result.returncode!=0 and 'differs' in result.stderr
    assert not (tmp_path/'bad_response/labels.json').exists()
