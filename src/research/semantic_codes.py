"""Policy-independent categorical metadata from author object constructors.

Codes are public ontology nodes, not names recovered from entitlement rules.
Only named categorical types are eligible; numbered instances remain opaque.
"""
from copy import deepcopy
from dataclasses import replace
import re
from .model import Atom
from .negative_pattern_mining import graph_paths, graph_patterns, DEFAULTS
from .representation_diagnostics import FastPatternCache
from .log_adapter import catalogue_document, catalogue_from_document

TYPES = {'eWorkforce': {'Position', 'Group', 'PrimaryTenant'},
         'e-doc': {'Position', 'Type', 'Department', 'Office', 'Tenant', 'Recipient'}}
BLOCKS = {'eWorkforce': ('class EWorkforceCaseStudyGenerator', 'class UniversityCaseStudyGenerator'),
          'e-doc': ('class EDocumentCaseStudyGenerator', 'class GrantProposalCaseStudyGenerator')}


def constructor_vocabulary(source, family):
    start, end = BLOCKS[family]
    block = source[source.index(start):source.index(end, source.index(start))]
    records = []
    for match in re.finditer(r'String\[\]\s+\w+\s*=\s*\{([^}]+)\}|\b\w+\.id\s*=\s*"([^"\n]+)"\s*;', block):
        names = re.findall(r'"([^"\n]+)"', match.group(1)) if match.group(1) else [match.group(2)]
        line = source[:source.index(start)+match.start()].count('\n') + 1
        records.extend({'name': name, 'line': line} for name in names)
    return records


def categorical_mapping(object_text, namespace, family, vocabulary):
    """Accept object declarations only; no rule parser or reference input."""
    if any(line.strip().startswith('rule(') for line in object_text.splitlines()):
        raise ValueError('semantic mapping accepts object-only metadata')
    objects = {}
    for line in object_text.splitlines():
        m = re.match(r'\s*object\((\w+)\s*;\s*id\s*=\s*([^;\s)]+)', line)
        if m:
            if m[2] in objects: raise ValueError('duplicate public object')
            objects[m[2]] = m[1]
    names = {r['name'] for r in vocabulary}
    return {f'{namespace}__{kind}__{i}': {'type': kind, 'name': old,
            'code': f'sc_{kind}_{old}'}
            for i, (old, kind) in enumerate(sorted(objects.items()))
            if kind in TYPES[family] and old in names}


def enrich_catalogue(graph, mapping):
    schema = deepcopy(graph.schema); nodes = deepcopy(graph.nodes)
    schema['SemanticCode'] = {'parent': '', 'fields': {}}
    for kind in sorted({m['type'] for m in mapping.values()}):
        schema[kind]['fields']['semanticCode'] = ('SemanticCode', 'optional')
        for node in nodes.values():
            if node['__type__']==kind: node['semanticCode']=None
    for identity, metadata in mapping.items():
        if identity not in nodes or nodes[identity]['__type__'] != metadata['type']:
            raise ValueError('public categorical mapping does not match graph')
        code = metadata['code']
        nodes[identity]['semanticCode'] = code
        nodes[code] = {'id': code, '__type__': 'SemanticCode'}
    result = replace(graph, schema=schema, nodes=nodes,
        users={i:nodes[i] for i in graph.users}, resources={i:nodes[i] for i in graph.resources})
    return catalogue_from_document(catalogue_document(result))


def public_patterns(graph, st, rt):
    atoms = list(graph_patterns(graph, st, rt, DEFAULTS))
    # Only ontology identities may appear as unary constants. Instance IDs may not.
    for side, kind, roots in [('subject', st, graph.users), ('resource', rt, graph.resources)]:
        # The ontology encoding edge is metadata, not an extra business relation.
        # Preserve the original three-hop reach to the categorical object.
        for path, (terminal, many, reference) in graph_paths(graph, kind, DEFAULTS['reference_hops']+1).items():
            if terminal != 'SemanticCode' or not path.endswith('.semanticCode.id'): continue
            values = set()
            for i,n in roots.items():
                if n['__type__'] != kind: continue
                value = graph.resolve(side, i, path)
                values.update(value if isinstance(value, frozenset) else [] if value is None else [value])
            atoms.extend(Atom(side, path, 'contains_all' if many else 'in', (v,)) for v in sorted(values))
    return tuple(sorted(set(atoms), key=lambda a:a.key))


class RecoveryCache(FastPatternCache):
    """Full public-domain signatures permit sound alias elimination on train."""
    def part(self, key):
        import numpy as np
        from .evaluate import Evaluator
        pair = key[:2]
        if pair not in self.parts:
            st,rt = pair; atoms = public_patterns(self.dictionary_graph, st, rt)
            local = replace(self.catalogue,
                users={i:n for i,n in self.catalogue.users.items() if n['__type__']==st},
                resources={i:n for i,n in self.catalogue.resources.items() if n['__type__']==rt})
            evaluator = Evaluator(local); matrix = np.empty((evaluator.pair_n,len(atoms)),dtype=np.uint8)
            for j, atom in enumerate(atoms):
                bits = evaluator.atom_pairs(atom)
                matrix[:,j] = np.unpackbits(np.frombuffer(bits.to_bytes((evaluator.pair_n+7)//8,'little'),dtype=np.uint8),bitorder='little')[:evaluator.pair_n]
            self.features[pair]=atoms; self.parts[pair]=(evaluator,matrix)
        return self.features[pair], *self.parts[pair]
