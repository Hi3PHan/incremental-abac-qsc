"""Strict, finite-domain semantics for audited extracted policy documents.

This evaluator is deliberately separate from the legacy permit-only evaluator.
No combining priority, missing value, or natural-language meaning is inferred.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
import math

from .extracted_json import ExtractionInputError, normalize_row, read_document


def canonical(value):
    try:
        return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    except (ValueError, TypeError) as exc:
        raise ExtractionInputError('non-finite or unsupported JSON value') from exc


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


MISSING = object()
OPERATORS = {"IN", "NOT_IN", "EQUALS", "NOT_EQUALS", "LESS_THAN", "LESS_THAN_OR_EQUAL",
             "GREATER_THAN", "GREATER_THAN_OR_EQUAL", "EXISTS", "SUBSET"}


def lookup(path, subject, resource, environment):
    scope, _, name = path.partition(".")
    data = {"subject": subject, "object": resource, "environment": environment}.get(scope, {})
    # Flat dotted attribute names are supported as well as nested objects.
    if name in data:
        return data[name]
    for part in name.split("."):
        if not isinstance(data, dict) or part not in data:
            return MISSING
        data = data[part]
    return data


def validate_expression(expr):
    if not isinstance(expr, dict):
        raise ExtractionInputError("expression must be an object")
    if set(expr) in ({"all"}, {"any"}):
        children = next(iter(expr.values()))
        if not isinstance(children, list):
            raise ExtractionInputError("expression children must be an array")
        for child in children:
            validate_expression(child)
        return
    if set(expr) == {"not"}:
        validate_expression(expr["not"])
        return
    if set(expr) - {"attribute", "operator", "values", "attribute_ref"}:
        raise ExtractionInputError("unknown predicate field")
    op = expr.get("operator")
    if not isinstance(op, str) or op not in OPERATORS:
        raise ExtractionInputError(f"unsupported operator: {op}")
    if "attribute_ref" in expr and expr["attribute_ref"] is not None and not isinstance(expr["attribute_ref"], str):
        raise ExtractionInputError("attribute_ref must be a scoped string or null")
    for path in [expr.get("attribute"), *([expr["attribute_ref"]] if expr.get("attribute_ref") is not None else [])]:
        if not isinstance(path, str) or path.split(".")[0] not in {"subject", "object", "environment"} or len(path.split(".")) < 2 or any(not p for p in path.split(".")):
            raise ExtractionInputError(f"unscoped or invalid attribute: {path}")
    values = expr.get("values", [])
    if not isinstance(values, list) or any(type(v) not in (str, bool, int, float) or (type(v) is float and not math.isfinite(v)) for v in values):
        raise ExtractionInputError("predicate values must be finite JSON scalars")
    if expr.get("attribute_ref"):
        if values or op == "EXISTS":
            raise ExtractionInputError("invalid reference/literal combination")
    elif op in {"IN", "NOT_IN"}:
        if not values:
            raise ExtractionInputError("membership requires values")
    elif op == 'SUBSET':
        pass
    elif len(values) != 1:
        raise ExtractionInputError("comparison requires one value")
    if op == "EXISTS" and (len(values) != 1 or type(values[0]) is not bool):
        raise ExtractionInputError("EXISTS requires a Boolean")
    if op.startswith(("LESS_", "GREATER_")) and not expr.get("attribute_ref") and type(values[0]) not in (int, float):
        raise ExtractionInputError("numeric threshold needs a number or attribute_ref")


def evaluate_expression(expr, subject, resource, environment):
    """Return True/False/None, using strong Kleene AND/OR/NOT."""
    if "all" in expr or "any" in expr:
        key = "all" if "all" in expr else "any"
        decisive = False if key == "all" else True
        unknown = False
        for child in expr[key]:
            value = evaluate_expression(child, subject, resource, environment)
            if value is decisive:
                return decisive
            unknown |= value is None
        return None if unknown else not decisive
    if "not" in expr:
        result = evaluate_expression(expr["not"], subject, resource, environment)
        return None if result is None else not result
    left = lookup(expr["attribute"], subject, resource, environment)
    op = expr["operator"]
    if op == "EXISTS":
        return (left is not MISSING and left is not None) == expr["values"][0]
    right = (lookup(expr["attribute_ref"], subject, resource, environment)
             if expr.get("attribute_ref") else expr["values"])
    if left is MISSING or left is None or right is MISSING or right is None:
        return None
    def datum(value):
        if isinstance(value, (list, tuple, set, frozenset)):
            return all(type(v) in (str, bool, int, float) and
                       not (type(v) is float and not math.isfinite(v)) for v in value)
        return type(value) in (str, bool, int, float) and not (type(value) is float and not math.isfinite(value))
    if not datum(left) or not datum(right):
        return None
    if op in {"IN", "NOT_IN", "SUBSET"}:
        if not isinstance(right, (list, tuple, set, frozenset)):
            return None
        left_values = left if isinstance(left, (list, tuple, set, frozenset)) else [left]
        if op == "SUBSET":
            if not isinstance(left, (list, tuple, set, frozenset)):
                return None
            return all(any(type(a) is type(b) and a == b for b in right) for a in left_values)
        match = any(type(a) is type(b) and a == b for a in left_values for b in right)
        return match if op == "IN" else not match
    if not expr.get("attribute_ref"):
        right = right[0]
    if op in {"EQUALS", "NOT_EQUALS"}:
        match = type(left) is type(right) and canonical(left) == canonical(right)
        return match if op == "EQUALS" else not match
    if type(left) not in (int, float) or type(right) not in (int, float):
        return None
    return {"LESS_THAN": lambda: left < right, "LESS_THAN_OR_EQUAL": lambda: left <= right,
            "GREATER_THAN": lambda: left > right, "GREATER_THAN_OR_EQUAL": lambda: left >= right}[op]()


@dataclass(frozen=True)
class PolicyDecision:
    status: str
    permit_ids: tuple
    deny_ids: tuple
    unknown_ids: tuple


class JsonPolicyEvaluator:
    def __init__(self, rules):
        if not isinstance(rules, list) or any(not isinstance(r, dict) or
                not {"id", "effect", "actions", "condition"} <= set(r) or
                set(r) - {"id", "effect", "actions", "condition", "exclude", "action_conditions"} for r in rules):
            raise ExtractionInputError("invalid authorization rule fields")
        self.rules = deepcopy(rules)
        rules = self.rules
        ids = [r["id"] for r in rules]
        if len(set(map(canonical, ids))) != len(ids):
            raise ExtractionInputError("duplicate canonical rule id")
        self.by_id = {canonical(r["id"]): r for r in rules}
        self.by_action = {}
        for rule in rules:
            if type(rule['id']) not in (int, str) or (isinstance(rule['id'], str) and not rule['id']):
                raise ExtractionInputError("rule id must be an integer or nonempty string")
            if not isinstance(rule.get("effect"), str) or rule["effect"] not in {"Permit", "Deny"} or not isinstance(rule.get("actions"), list) or not rule["actions"] or any(not isinstance(a, str) or not a for a in rule["actions"]):
                raise ExtractionInputError("authorization rule needs actions and effect")
            if not isinstance(rule.get('action_conditions', {}), dict) or not isinstance(rule.get('exclude', []), list):
                raise ExtractionInputError("invalid action conditions or exceptions")
            validate_expression(rule["condition"])
            for action, condition in rule.get("action_conditions", {}).items():
                if action not in rule["actions"]:
                    raise ExtractionInputError("action condition references absent action")
                validate_expression(condition)
            for excluded in rule.get("exclude", []):
                other = self.by_id.get(canonical(excluded))
                if rule["effect"] != "Permit" or other is None or other["effect"] != "Deny":
                    raise ExtractionInputError("explicit exceptions must reference Deny rules")
            for action in rule["actions"]:
                self.by_action.setdefault(action, []).append(rule)

    def matches(self, rule, subject, resource, environment, action):
        result = evaluate_expression(rule["condition"], subject, resource, environment)
        if action in rule.get("action_conditions", {}):
            extra = evaluate_expression(rule["action_conditions"][action], subject, resource, environment)
            result = False if result is False or extra is False else None if result is None or extra is None else True
        for excluded in rule.get("exclude", []):
            deny = self.by_id[canonical(excluded)]
            if action not in deny["actions"]:
                continue
            match = self.matches(deny, subject, resource, environment, action)
            if match is True:
                return False
            if match is None and result is not False:
                result = None
        return result

    def decide(self, subject, resource, environment, action, enabled_permits=None):
        permit, deny, unknown = [], [], []
        for rule in self.by_action.get(action, []):
            if rule["effect"] == "Permit" and enabled_permits is not None and canonical(rule["id"]) not in enabled_permits:
                continue
            result = self.matches(rule, subject, resource, environment, action)
            if result is None:
                unknown.append(rule["id"])
            elif result:
                (permit if rule["effect"] == "Permit" else deny).append(rule["id"])
        status = "Conflict" if permit and deny else "Indeterminate" if unknown else "Permit" if permit else "Deny"
        return PolicyDecision(status, tuple(permit), tuple(deny), tuple(unknown))


def audit_source(source_path, manifest_path, *, allow_unresolved=False):
    rows, manifest = read_document(source_path), read_document(manifest_path)
    if not isinstance(rows, list) or not isinstance(manifest, dict) or manifest.get("format") != 'json-mining-repairs-v1' or manifest.get("source_sha256") != digest(rows):
        raise ExtractionInputError("repair manifest does not match source document")
    if any(not isinstance(r, dict) or set(r) != {'id', 'policy_text', 'rule'} or
           type(r['id']) not in (int, str) or not isinstance(r['policy_text'], str) for r in rows):
        raise ExtractionInputError("invalid source row shape")
    repairs = manifest.get("rows", [])
    if not isinstance(repairs, list) or any(not isinstance(r, dict) or
            not {'id', 'raw_sha256', 'kind', 'reason'} <= set(r) for r in repairs):
        raise ExtractionInputError('invalid repair entries')
    keyed = {canonical(r["id"]): r for r in repairs}
    if len(keyed) != len(repairs) or len({canonical(r.get('id')) for r in rows}) != len(rows):
        raise ExtractionInputError("duplicate source/repair id")
    if set(keyed) != {canonical(r.get("id")) for r in rows}:
        raise ExtractionInputError("every source row requires exactly one audit entry")
    rules, constraints, audit = [], [], []
    for raw in rows:
        entry = keyed[canonical(raw["id"])]
        if entry.get("raw_sha256") != digest(raw) or not entry.get("reason"):
            raise ExtractionInputError(f"stale or unexplained repair: {raw['id']}")
        kind = entry.get("kind")
        if kind == "authorization":
            replacement = deepcopy(entry["replacement"])
            if replacement["id"] != raw["id"]:
                raise ExtractionInputError("repair changed source id")
            rules.append(replacement)
        elif kind in {"integrity", "obligation"}:
            replacement = deepcopy(entry["replacement"])
            if set(replacement) != {'when', 'require'}:
                raise ExtractionInputError("constraint requires exactly when and require")
            validate_expression(replacement["when"])
            validate_expression(replacement["require"])
            constraints.append(dict(id=raw["id"], kind=kind, **replacement))
        else:
            if allow_unresolved:
                audit.append(dict(id=raw['id'], policy_text=raw['policy_text'], raw=raw,
                    structural_normalization=normalize_row(raw).document(), kind=kind,
                    status='needs_correction', reason=entry['reason'], replacement=None))
                continue
            raise ExtractionInputError(f"unresolved row {raw['id']}: {entry.get('reason')}")
        audit.append(dict(id=raw["id"], policy_text=raw["policy_text"], raw=raw,
                          structural_normalization=normalize_row(raw).document(),
                          kind=kind, status="resolved_for_simulation", replacement=replacement,
                          reason=entry["reason"]))
    if all(a['status'] == 'resolved_for_simulation' for a in audit):
        JsonPolicyEvaluator(rules)
    return rules, constraints, audit, manifest


def check_constraint(constraint, subject, resource, environment):
    when = evaluate_expression(constraint["when"], subject, resource, environment)
    required = evaluate_expression(constraint["require"], subject, resource, environment)
    return True if when is False or required is True else None if when is None or required is None else False
