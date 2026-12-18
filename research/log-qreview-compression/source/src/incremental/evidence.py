"""Public, frozen-P0 admission for cumulative structural mining evidence.

P0 denial selects an observation for mining; it is not an authorization label.
Operational records are kept intact.  No reference policy or target is read.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
import sys
from time import perf_counter

from .models import Decision
from .policy import SemanticCache, evaluate_policy


def public_value(value):
    if isinstance(value, dict):
        return {str(k): public_value(v) for k, v in sorted(value.items(), key=lambda p: str(p[0]))}
    if isinstance(value, (set, frozenset)):
        return sorted((public_value(v) for v in value), key=repr)
    if isinstance(value, (list, tuple)):
        return [public_value(v) for v in value]
    return value


def public_fingerprint(value):
    payload = json.dumps(public_value(value), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def catalogue_fingerprint(users, objects):
    return public_fingerprint(dict(users=users, objects=objects))


def policy_fingerprint(rules):
    return public_fingerprint(sorted((asdict(r) for r in rules), key=lambda r: json.dumps(public_value(r), sort_keys=True)))


def structural_snapshot(graph_store, biclique_index):
    """Canonical observable graph metadata and exact biclique index."""
    graphs = graph_store.graphs if hasattr(graph_store, "graphs") else graph_store
    graph = {}
    for action, item in sorted(graphs.items()):
        edges = []
        for left, right, metadata in item.edges(data=True):
            if item.nodes[left]["bipartite"] != 0:
                left, right = right, left
            edges.append(dict(subject=left, object=right, metadata=public_value(metadata)))
        graph[action] = dict(nodes=[(n, public_value(d)) for n, d in sorted(item.nodes(data=True))],
                             edges=sorted(edges, key=lambda e: (e["subject"], e["object"])))
    bicliques = {action: [dict(subjects=sorted(b.users), objects=sorted(b.resources))
                          for b in sorted(items, key=lambda b: (tuple(sorted(b.users)), tuple(sorted(b.resources))))]
                 for action, items in sorted(biclique_index.items())}
    return dict(graph=graph, bicliques=bicliques,
                graph_sha256=public_fingerprint(graph), biclique_index_sha256=public_fingerprint(bicliques))


class FrozenEvidenceAdmission:
    """Admission state for one immutable-catalogue, additive-policy stream."""

    def __init__(self, initial_rules, users, objects, semantic_cache=None):
        started = perf_counter()
        self.initial_rules = tuple(deepcopy(list(initial_rules)))
        self.initial_policy_sha256 = policy_fingerprint(self.initial_rules)
        self.catalogue_sha256 = catalogue_fingerprint(users, objects)
        self.semantic_cache = semantic_cache if semantic_cache is not None else SemanticCache()
        self.initial_permissions = frozenset(self.semantic_cache.policy(self.initial_rules, users, objects))
        self._previous_permissions = self.initial_permissions
        self._counts = Counter()
        self._seconds = Counter(initialization_seconds=perf_counter() - started)
        self._seen_requests = {}
        self._admission_cache = {}

    def validate_context(self, *, initial_rules, users, objects, current_rules):
        started = perf_counter()
        if policy_fingerprint(self.initial_rules) != self.initial_policy_sha256:
            raise ValueError("Frozen mining P0 was modified")
        if policy_fingerprint(initial_rules) != self.initial_policy_sha256:
            raise ValueError("Mining P0 changed during a frozen evidence epoch")
        if catalogue_fingerprint(users, objects) != self.catalogue_sha256:
            raise ValueError("Mining catalogue changed during a frozen evidence epoch")
        current = frozenset(self.semantic_cache.policy(current_rules, users, objects))
        self._counts["policy_semantic_guard_calls"] += 1
        if not self._previous_permissions.issubset(current):
            raise ValueError("initial_gap supports additive policy semantics only")
        self._previous_permissions = current
        self._seconds["context_guard_seconds"] += perf_counter() - started

    def admission_decisions(self, records, *, initial_rules, users, objects, current_rules):
        self.validate_context(initial_rules=initial_rules, users=users, objects=objects, current_rules=current_rules)
        started = perf_counter()
        result = {}
        for record in records:
            request = record.request
            if request.subject_id not in users or request.object_id not in objects:
                raise ValueError("Observation refers to an entity outside the frozen mining catalogue")
            if (public_value(request.subject_attributes) != public_value(users[request.subject_id])
                    or public_value(request.object_attributes) != public_value(objects[request.object_id])):
                raise ValueError("Observation attributes do not match the frozen mining catalogue")
            signature = (request.permission, public_fingerprint(dict(subject=request.subject_attributes,
                          object=request.object_attributes)), request.batch_id, request.timestamp)
            if request.request_id in self._seen_requests:
                if self._seen_requests[request.request_id] != signature:
                    raise ValueError("Conflicting observations share a request ID")
                self._counts["duplicate_input_ids"] += 1
                self._counts["admission_cache_hits"] += 1
                result[request.request_id] = self._admission_cache[request.request_id]
                continue
            self._seen_requests[request.request_id] = signature
            decision, _ = evaluate_policy(self.initial_rules, request.subject_attributes,
                                          request.object_attributes, request.action)
            result[request.request_id] = decision
            self._admission_cache[request.request_id] = decision
            self._counts["baseline_evaluations"] += 1
            self._counts["baseline_denied"] += decision is Decision.DENY
            self._counts["baseline_denied_operational_permit"] += (
                decision is Decision.DENY and record.decision is Decision.PERMIT)
        self._seconds["admission_seconds"] += perf_counter() - started
        return result

    def note_trace_seconds(self, seconds):
        self._seconds["trace_seconds"] += seconds

    def stats(self):
        return dict(initial_policy_sha256=self.initial_policy_sha256, catalogue_sha256=self.catalogue_sha256,
                    **{k: self._counts[k] for k in ["baseline_evaluations", "baseline_denied",
                       "baseline_denied_operational_permit", "duplicate_input_ids", "policy_semantic_guard_calls"]},
                    admission_cache_hits=self._counts["admission_cache_hits"],
                    retained_request_ids=len(self._seen_requests),
                    **{k: float(self._seconds[k]) for k in ["initialization_seconds", "context_guard_seconds",
                       "admission_seconds", "trace_seconds"]},
                    initial_permission_count=len(self.initial_permissions),
                    current_guard_permission_count=len(self._previous_permissions),
                    retained_semantic_set_shallow_bytes=(sys.getsizeof(self.initial_permissions)
                        + sys.getsizeof(self._previous_permissions)),
                    memory_scope="Shallow frozenset container bytes only; permission tuples/cache storage are shared and excluded; not RSS",
                    # Exact serialized payload sizes, not Python/process memory.
                    frozen_policy_serialized_bytes=len(json.dumps(public_value([asdict(r) for r in self.initial_rules])).encode()),
                    semantic_cache=self.semantic_cache.info())
