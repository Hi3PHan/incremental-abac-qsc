"""Auditable extension compiled from copies; vendor files are never modified.

Only seeded Boolean and bounded degree draws change. Schema, reference rules,
object construction and inverse-reference maintenance stay with the generator.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import re

from .baselines import ROOT, JAVA, run_process, require_success, author_permissions
from .evaluate import Evaluator, positions
from .io import rule_json
from .log_adapter import catalogue_document, catalogue_from_document, file_hash
from .parser import parse
from .relational_populations import namespace_catalogue, namespace_rules
from .reporting import oral_catalogue_text, oral_rules_text

VERSION = 'author_generator_extension_v1'
SOURCE = ROOT/'vendor/research/oral_greedy/ReBAC-Miner-Software-Release-06-28/greedy-algorithm'
DEGREES = {
    'NprimaryTenantPerEworkforceHelpdeskOperatorDistrib', 'NprimaryTenantPerHelpdeskProviderDistrib',
    'NassignedTechniciansPerTaskDistrib', 'NviewDelegateesTechniciansPerTaskDistrib',
    'NcompleteDelegateesTechniciansPerTaskDistrib', 'NadditionalCertificationsPerTechnicianDistrib',
    'NtenantPerResellerOperator', 'NtenantPerhelpdeskOperator', 'NdocSentPerEmployee',
    'NcreateDelegateesSubtenantPereDocApp',
}
RELATION_PROBABILITIES = {'workOrderHasParentProb', 'workOnProjectProb', 'receivedDocumentProb',
    'relatedProjectProb', 'readAllDelegatorProb', 'customerOfLargeBankLeasingProb', 'sentInvoiceProb'}


def write_json(path, value):
    path=Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True)+'\n')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def provenance():
    files=sorted((SOURCE/'src/util').glob('*.java'))
    return dict(version=VERSION, vendor_sha256=digest({p.name:file_hash(p) for p in files}),
        extension_sha256=digest({p.name:file_hash(p) for p in [Path(__file__),
            ROOT/'experiments/java/PopulationGeneratorV1.java']}),
        degree_draws=sorted(DEGREES), relation_probabilities=sorted(RELATION_PROBABILITIES),
        density_semantics='bounded stochastic rounding of selected degree draws; relation Bernoulli p*d capped at 1',
        attribute_semantics='Boolean Bernoulli odds multiplier; deterministic/fixed attributes retain author construction',
        bounds='retain original min/max and object construction; target multipliers are not guaranteed realized densities')


def compile_generator():
    receipt=provenance(); folder=ROOT/'.research-runtime/population-generator-v1'/digest(receipt)
    if (folder/'classes/util/PopulationGeneratorV1.class').exists():return folder,receipt
    copies=folder/'sources'; copies.mkdir(parents=True, exist_ok=True)
    for path in sorted((SOURCE/'src/util').glob('*.java')):
        text=path.read_text()
        if path.name=='CaseStudyGenerator.java':
            # Apply only in the two requested families, with exact named matches.
            for start,end in [('class EWorkforceCaseStudyGenerator', 'class UniversityCaseStudyGenerator'),
                              ('class EDocumentCaseStudyGenerator', 'class GrantProposalCaseStudyGenerator')]:
                lo=text.index(start); hi=text.index(end,lo); block=text[lo:hi]
                block=re.sub(r'(?m)^(\s*)BooleanDistrib (\w+) = new BooleanDistrib\(([^;]+)\);',
                    lambda m: f'{m[1]}BooleanDistrib {m[2]} = PopulationGeneratorV1.bool({m[3]}, sg, '
                              f'{str(m[2] in RELATION_PROBABILITIES).lower()});',block)
                for name in DEGREES:
                    block=re.sub(r'(UniformDistrib '+name+r' = )new UniformDistrib\(',
                                 r'\1new PopulationGeneratorV1.Degree(',block)
                text=text[:lo]+block+text[hi:]
        (copies/path.name).write_text(text)
    (copies/'PopulationGeneratorV1.java').write_bytes((ROOT/'experiments/java/PopulationGeneratorV1.java').read_bytes())
    classes=folder/'classes'; classes.mkdir(exist_ok=True)
    jars=sorted((SOURCE/'lib').glob('*.jar'))
    argsfile=folder/'sources.args'
    argsfile.write_text('\n'.join('"'+str(p)+'"' for p in sorted(copies.glob('*.java'))))
    result=run_process([JAVA/'javac','-encoding','UTF-8','-cp',os.pathsep.join(map(str,[SOURCE/'bin',*jars])),
        '-d',classes,'@'+str(argsfile)],folder/'compile',timeout=120,memory_gib=2)
    require_success(result,'population generator compilation')
    write_json(folder/'extension.json',receipt)
    return folder,receipt


def distribution(graph):
    primitive=defaultdict(Counter); degrees=defaultdict(list); signatures=[]
    for node in graph.nodes.values():
        attrs=[]; refs=[]
        for field,(kind,multiplicity) in sorted(graph.fields(node['__type__']).items()):
            value=node.get(field); key=node['__type__']+'.'+field
            if kind in graph.schema:
                destinations=sorted(value) if isinstance(value,frozenset) else ([] if value is None else [value])
                degrees[key].append(len(destinations))
                refs.append((field,tuple(sorted(Counter(graph.nodes[v]['__type__'] for v in destinations).items()))))
            else:
                normalized=sorted(value) if isinstance(value,frozenset) else value
                primitive[key][json.dumps(normalized,sort_keys=True)]+=1
                attrs.append((field,json.dumps(normalized,sort_keys=True)))
        signatures.append((node['__type__'],tuple(attrs),tuple(refs)))
    return dict(objects=len(graph.nodes), subjects=len(graph.users),resources=len(graph.resources),
        universe=len(graph.users)*len(graph.resources)*len(graph.actions),
        objects_by_type=dict(Counter(n['__type__'] for n in graph.nodes.values())),
        attributes={k:dict(v) for k,v in sorted(primitive.items())},
        relation_degrees={k:dict(n=len(v),mean=sum(v)/len(v),min=min(v),max=max(v),histogram=dict(Counter(v)))
            for k,v in sorted(degrees.items())},
        id_invariant_fingerprint=digest(sorted(signatures)))


def generate(spec, folder, *, native=True):
    folder=Path(folder); folder.mkdir(parents=True,exist_ok=False)
    runtime,receipt=compile_generator()
    cp=os.pathsep.join(map(str,[runtime/'classes',*sorted((SOURCE/'lib').glob('*.jar'))]))
    process=run_process([JAVA/'java','-XX:ActiveProcessorCount=1','-Xmx2g','-cp',cp,
        'util.PopulationGeneratorV1',spec['family'],spec['N'],spec['seed'],spec['density'],spec['odds'],folder],
        folder/'generation',timeout=120,memory_gib=2)
    require_success(process,'population generation')
    dataset=parse(folder/'original.abac_txt',allow_source_repairs=False)
    original=dataset.catalogue
    # Java's released parser splits conditions at the literal substring "and".
    # Human labels such as "standard" therefore cannot be used as ID prefixes.
    namespace='pop_'+hashlib.sha256(spec['id'].encode()).hexdigest()[:12]
    graph,mapping=namespace_catalogue(original,namespace)
    rules=namespace_rules(dataset.reference_rules,original,mapping)
    # Strict catalogue validation checks required fields and typed references.
    catalogue_from_document(catalogue_document(graph))
    evaluator=Evaluator(graph); truth=evaluator.policy(rules)
    old=Evaluator(original)
    expected=evaluator.permission_bits((mapping[s],mapping[r],a)
        for i in positions(old.policy(dataset.reference_rules)) for s,r,a in [old.permission(i)])
    if truth!=expected:raise ValueError('namespace changed reference decisions')
    source=folder/'reference.oral';source.write_text(oral_catalogue_text(graph)+oral_rules_text(rules))
    if native:
        permissions,native_process=author_permissions(source,'ORAL2',folder/'native',timeout=120)
        if evaluator.permission_bits(permissions)!=truth:raise ValueError('native reference disagreement')
    else:native_process=None
    write_json(folder/'graph.json',catalogue_document(graph))
    write_json(folder/'reference.json',dict(rules=[rule_json(r) for r in rules]))
    write_json(folder/'distribution.json',distribution(graph))
    write_json(folder/'validity.json',dict(valid=True,namespace_matched=True,native_matched=native,
        namespace_mapping_sha256=digest(mapping),process=process,native_process=native_process,
        generator=receipt,repairs=dataset.repairs))
    return dict(spec, namespace=namespace,generator=receipt,schema_sha256=digest(graph.schema),
        reference_sha256=digest([rule_json(r) for r in dataset.reference_rules]),
        artifacts={name:file_hash(folder/name) for name in ['graph.json','reference.json','reference.oral',
            'distribution.json','validity.json','original.abac_txt']})
