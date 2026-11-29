"""Typed research interfaces; catalogues deliberately contain no target policy."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import hashlib
from typing import Any, Protocol

Permission = tuple[str, str, str]


def canonical_key_value(value):
    if isinstance(value,frozenset):
        return ('set',tuple(sorted((canonical_key_value(v) for v in value),key=repr)))
    if isinstance(value,tuple):return tuple(canonical_key_value(v) for v in value)
    return (type(value).__name__,value)


class Label(str, Enum):
    PERMIT = "PERMIT"
    DENY = "DENY"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class Observation:
    permission: Permission
    observed_decision: Label
    confirmed_label: Label = Label.UNKNOWN
    timestamp: int = 0
    graph_version: str = "0"
    provenance: str = "unconfirmed"

    def __post_init__(self):
        if self.confirmed_label != Label.UNKNOWN and self.provenance == "unconfirmed":
            raise ValueError("confirmed labels require provenance")


@dataclass(frozen=True)
class Atom:
    side: str
    path: str
    op: str
    value: tuple[Any, ...] = ()
    other_path: str = ""

    @property
    def key(self):
        return self.side, self.path, self.op, repr(canonical_key_value(self.value)), self.other_path


@dataclass(frozen=True)
class Rule:
    atoms: tuple[Atom, ...]
    actions: frozenset[str]
    language: str = "ABAC"
    patterns: tuple[tuple[str, ...], ...] = ()

    @property
    def key(self):
        return self.language, tuple(a.key for a in self.atoms), tuple(sorted(self.actions)), self.patterns

    @property
    def rule_id(self):
        return hashlib.sha256(repr(self.key).encode()).hexdigest()[:16]

    @property
    def wsc(self):
        if self.language == "PATH":
            return sum(map(len, self.patterns)) + len(self.actions)
        total = len(self.actions)
        for atom in self.atoms:
            if atom.op == "isa":
                # ORAL type declarations are not counted as condition atoms.
                continue
            oral = self.language in {'ORAL2', 'ORAL2_SHARED3'}
            if oral and atom.op.startswith('not_'):
                total += 1
            if atom.op.removeprefix('not_') == 'shared3':
                total += len(atom.value)
                continue
            if atom.side == "constraint":
                total += (len(atom.path.split('.')) + len(atom.other_path.split('.'))
                          if oral else 1)
            else:
                values = sum(len(v) if isinstance(v, frozenset) else 1 for v in atom.value)
                total += values + (len(atom.path.split('.')) if oral else 0)
        return total

    @property
    def uses_identity(self):
        return (any(a.side != "constraint" and a.path.split('.')[-1] in {"uid", "rid", "id"}
                    for a in self.atoms) or
                any(label.lstrip('-').startswith('id:') for p in self.patterns for label in p) or
                any(a.op.removeprefix('not_') == 'shared3' and
                    any(label.lstrip('-').startswith('id:') for label in a.value) for a in self.atoms))


@dataclass
class Catalogue:
    users: dict[str, dict]
    resources: dict[str, dict]
    actions: tuple[str, ...]
    nodes: dict[str, dict] = field(default_factory=dict)
    schema: dict[str, dict] = field(default_factory=dict)
    language: str = "ABAC"
    graph_version: str = "0"
    required_subject: frozenset[str] = frozenset()
    required_resource: frozenset[str] = frozenset()
    abac_empty_set_compat: bool = False

    def ancestors(self, kind):
        result = []
        while kind:
            if kind in result:
                raise ValueError("inheritance cycle")
            result.append(kind)
            kind = self.schema[kind].get("parent", "")
        return result

    def fields(self, kind):
        result = {}
        for parent in reversed(self.ancestors(kind)):
            result.update(self.schema[parent]["fields"])
        return result

    def resolve(self, side: str, identity: str, path: str):
        attributes = (self.users if side == "subject" else self.resources)[identity]
        if self.language == "ABAC":
            return attributes.get(path)
        current = [identity]
        many = False
        for segment in path.split('.'):
            next_values = []
            for value in current:
                if value is None or value not in self.nodes:
                    continue
                node = self.nodes[value]
                item = node.get(segment)
                spec = self.fields(node["__type__"]).get(segment)
                if spec and spec[1] == "many":
                    many = True
                if isinstance(item, frozenset):
                    next_values.extend(item)
                elif item is not None:
                    next_values.append(item)
            current = next_values
        if many:
            return frozenset(current)
        return current[0] if current else None


@dataclass
class Dataset:
    catalogue: Catalogue
    reference_rules: tuple[Rule, ...]
    source_sha256: str
    repairs: tuple[dict, ...] = ()
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Proposal:
    operation: str
    rule: Rule | None = None
    previous: Rule | None = None

    def __post_init__(self):
        if self.operation not in {"add", "remove", "replace"}:
            raise ValueError("unknown proposal operation")
        if self.operation in {"add", "replace"} and self.rule is None:
            raise ValueError("proposal requires new rule")
        if self.operation in {"remove", "replace"} and self.previous is None:
            raise ValueError("proposal requires previous rule")

    @property
    def key(self):
        return self.operation, self.rule.key if self.rule else (), self.previous.key if self.previous else ()


class Miner(Protocol):
    def fit(self, observations: list[Observation], now: int = 0): ...
    def update(self, observations: list[Observation], catalogue: Catalogue | None = None, now: int = 0): ...
    def propose(self, deployed: tuple[Rule, ...]) -> list[Proposal]: ...
