"""Independent export and structural metrics; never used to select mined rules.

ORAL syntactic similarity follows Bui--Stoller, SACMAT 2020, section 6.2.
Keep both directional scores: best-match averaging is not symmetric.
"""
from __future__ import annotations
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from .model import canonical_key_value
from .io import value_text,rule_from_json


def oral_value_text(value):
    """Native ORAL uses comma-separated sets, unlike the flat ABAC writer."""
    if isinstance(value,(tuple,frozenset)):
        return '{'+', '.join(oral_value_text(v) for v in sorted(value,key=repr))+'}'
    return value_text(value)


def oral_rules_text(rules):
    lines=[]
    operators={'eq':'=','contains':'contains','elem_of':'in','superset':'supseteq','subset':'subseteq'}
    for rule in rules:
        if rule.language!='ORAL2' or rule.patterns:raise ValueError('ORAL exporter requires ORAL2 AST rules')
        kinds={};sides={'subject':[],'resource':[]};constraints=[]
        for atom in rule.atoms:
            if atom.op=='isa':
                if atom.side in kinds:raise ValueError('multiple type declarations are not representable')
                kinds[atom.side]=atom.value[0];continue
            negated=atom.op.startswith('not_');op=atom.op[4:] if negated else atom.op
            suffix='(!=)' if negated else ''
            if atom.side=='constraint':
                if op not in operators:raise ValueError(f'unsupported ORAL constraint: {op}')
                constraints.append(f'{atom.path} {operators[op]} {atom.other_path}'+suffix)
            else:
                token={'in':'in','contains_all':'contains'}.get(op)
                if token is None:raise ValueError(f'unsupported ORAL condition: {op}')
                if atom.path=='__type__':raise ValueError('undeclared __type__ conditions cannot be exported to ORAL')
                sides[atom.side].append(f'{atom.path} {token} {oral_value_text(atom.value)}'+suffix)
        if set(kinds)!={'subject','resource'}:raise ValueError('ORAL rules require two type declarations')
        lines.append('rule('+ '; '.join([kinds['subject'],' and '.join(sides['subject']),
            kinds['resource'],' and '.join(sides['resource']),' and '.join(constraints),oral_value_text(tuple(rule.actions))])+')')
    return '\n'.join(lines)+'\n'


def oral_native_catalogue(catalogue):
    """Released Java reads {} as an invalid empty-string reference.

    ORAL2 signed path predicates treat an empty set and null alike. Retain the
    richer public JSON graph, and use the accepted null spelling for text only.
    """
    nodes={identity:{name:(None if isinstance(value,frozenset) and not value else value)
        for name,value in node.items()} for identity,node in catalogue.nodes.items()}
    return replace(catalogue,nodes=nodes,users={i:nodes[i] for i in catalogue.users},
                   resources={i:nodes[i] for i in catalogue.resources})


def oral_catalogue_text(catalogue):
    if catalogue.language!='ORAL2':raise ValueError('ORAL export requires an object catalogue')
    catalogue=oral_native_catalogue(catalogue)
    lines=[];done=set()
    def emit(kind):
        if kind in done:return
        parent=catalogue.schema[kind].get('parent','')
        if parent:emit(parent)
        fields=[name+':'+target+{'many':'*','optional':'?','one':''}[multiplicity]
                for name,(target,multiplicity) in sorted(catalogue.schema[kind]['fields'].items())]
        lines.append('class('+ '; '.join([kind,parent,*fields])+')');done.add(kind)
    for kind in sorted(catalogue.schema):emit(kind)
    # The author's parser resolves forward references and inherited fields here.
    lines.append('# End Of Class Model')
    for identity,node in sorted(catalogue.nodes.items()):
        attrs=['id='+identity]
        attrs += [name+'='+oral_value_text(value) for name,value in sorted(node.items()) if name not in {'id','__type__'}]
        lines.append('object('+ '; '.join([node['__type__'],*attrs])+')')
    return '\n'.join(lines)+'\n'


def _jaccard(left,right):
    union=left|right
    return len(left&right)/len(union) if union else 1.0


def _conditions(rule,side):
    return [a for a in rule.atoms if a.side==side and a.op!='isa']


def _condition_similarity(left,right):
    paths={a.path for a in left+right}
    if not paths:return 1.0
    score=0.
    for a in left:
        matches=[b for b in right if b.path==a.path]
        if not matches:continue
        candidates=[]
        for b in matches:
            # In the paper's ORAL grammar multiplicity determines the unary
            # operator. Explicitly refuse operator-mismatched AST extensions.
            if a.op.removeprefix('not_')!=b.op.removeprefix('not_'):continue
            signs=float(a.op.startswith('not_')==b.op.startswith('not_'))
            vals=_jaccard({canonical_key_value(v) for v in a.value},{canonical_key_value(v) for v in b.value})
            candidates.append((1.+signs+vals)/3.)
        score+=max(candidates,default=0.)
    # Valid ORAL atomic-condition sets have at most one atom per path. Our
    # canonical extractor can retain several same-path atoms before simplify;
    # these need consolidation or an explicit non-paper metric, not clipping.
    if len({a.path for a in left})!=len(left) or len({a.path for a in right})!=len(right):
        raise ValueError('paper structural metric requires one unary condition per path')
    return score/len(paths)


def oral_rule_similarity(left,right):
    if left.language!=right.language or left.language!='ORAL2':raise ValueError('ORAL metric cannot cross policy languages')
    def kind(rule,side):
        return next((a.value for a in rule.atoms if a.side==side and a.op=='isa'),())
    subject=float(kind(left,'subject')==kind(right,'subject'))
    resource=float(kind(left,'resource')==kind(right,'resource'))
    constraints=_jaccard({a.key for a in left.atoms if a.side=='constraint'},
                         {a.key for a in right.atoms if a.side=='constraint'})
    return (subject+resource+_condition_similarity(_conditions(left,'subject'),_conditions(right,'subject'))+
            _condition_similarity(_conditions(left,'resource'),_conditions(right,'resource'))+
            constraints+_jaccard(set(left.actions),set(right.actions)))/6.


def oral_policy_similarity(left,right):
    if not left:return 1.0 if not right else 0.0
    return sum(max((oral_rule_similarity(a,b) for b in right),default=0.) for a in left)/len(left)


def reference_metrics(row,reference_folder):
    """Add independent post-run metrics without changing the mined artifact."""
    if row.get('language')!='ORAL2':return {}
    folder=Path(reference_folder)/row['dataset'];gate=folder/'validation.json'
    if not gate.exists():return dict(structural_reference_status='missing_reference')
    validation=json.loads(gate.read_text());path=folder/'rules.json'
    if (validation.get('status')!='validated' or validation.get('source_sha256')!=row.get('source_sha256')
        or not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest()!=validation.get('rules_sha256')):
        return dict(structural_reference_status='stale_or_failed_reference')
    learned=Path(row['artifact_folder'])/'rules.json'
    if not learned.exists():return dict(structural_reference_status='missing_mined_rules')
    left=[rule_from_json(r) for r in json.loads(learned.read_text())]
    right=[rule_from_json(r) for r in json.loads(path.read_text())]
    result=dict(structural_reference_status='validated',reference_kind=validation['reference_kind'],
                simplified_reference_wsc=validation['simplified_reference_wsc'],
                structural_reference_implementation_sha256=validation['implementation_sha256'])
    if row.get('wsc') is not None and result['simplified_reference_wsc']:
        result['wsc_ratio_simplified_reference']=row['wsc']/result['simplified_reference_wsc']
    try:
        result['syntactic_similarity_mined_to_reference']=oral_policy_similarity(left,right)
        result['syntactic_similarity_reference_to_mined']=oral_policy_similarity(right,left)
    except ValueError as exc:
        result.update(structural_reference_status='grammar_metric_gap',structural_metric_error=str(exc))
    return result
