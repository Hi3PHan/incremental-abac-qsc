"""Incremental policy integration from structured natural-language extractions.

Rows are policy assertions, never fabricated access events or ground truth for
the historical log-mining benchmark. Only identical predicate bodies with the
same effect are grouped; their action sets can then be unioned exactly.
"""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any


FORMAT = "abac-extracted-policy-state-v1"
OPERATORS = {
    "IN", "NOT_IN", "EQUALS", "NOT_EQUALS", "LESS_THAN",
    "LESS_THAN_OR_EQUAL", "GREATER_THAN", "GREATER_THAN_OR_EQUAL", "EXISTS",
}
ORDER_OPERATORS = {
    "LESS_THAN", "LESS_THAN_OR_EQUAL", "GREATER_THAN", "GREATER_THAN_OR_EQUAL",
}
SCOPES = {"subject", "object", "environment"}


class ExtractionInputError(ValueError):
    """A document cannot be interpreted without dropping information."""


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _unique(values: list) -> list:
    # JSON keys distinguish True, 1 and 1.0, unlike Python set equality.
    return [value for _, value in sorted({_canonical(v): v for v in values}.items())]


def _source_key(value: Any) -> str:
    if type(value) not in {str, int} or (isinstance(value, str) and not value.strip()):
        raise ExtractionInputError("id must be a nonempty string or an integer")
    return _canonical(value)


def _json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ExtractionInputError(f"duplicate JSON object field: {key}")
        result[key] = value
    return result


def read_document(path: str | Path):
    """Read strict JSON; do not silently accept duplicate fields or NaN."""
    def reject_constant(value):
        raise ExtractionInputError(f"non-finite JSON number: {value}")

    try:
        return json.loads(Path(path).read_text(encoding="utf-8-sig"),
                          object_pairs_hook=_json_object, parse_constant=reject_constant)
    except json.JSONDecodeError as exc:
        raise ExtractionInputError(
            f"invalid JSON at line {exc.lineno}, column {exc.colno}: {exc.msg}"
        ) from exc


def read_extracted_rows(path: str | Path) -> list[dict]:
    rows = read_document(path)
    if not isinstance(rows, list):
        raise ExtractionInputError("extracted input must be a JSON array of rows")
    return rows


def _path(value, default_scope, issues, location):
    if not isinstance(value, str) or not value.strip():
        raise ExtractionInputError(f"{location}: attribute must be a nonempty string")
    path = value.strip()
    if path.startswith("enviroment."):
        path = "environment." + path[len("enviroment."):]
        issues.append(dict(severity="info", code="environment_alias",
                           location=location, original=value, normalized=path))
    prefix = path.split(".", 1)[0]
    if prefix in SCOPES:
        if "." not in path or any(not p.strip() for p in path.split(".")):
            raise ExtractionInputError(f"{location}: empty attribute path segment")
    elif default_scope is not None:
        path = default_scope + "." + path
    else:
        issues.append(dict(severity="error", code="unscoped_attribute",
                           location=location, attribute=path,
                           message="Specify subject, object or environment; no scope inferred."))
    if path.split(".", 1)[0] in SCOPES and any(not p.strip() for p in path.split(".")):
        raise ExtractionInputError(f"{location}: empty attribute path segment")
    return path


def _predicate(atom, default_scope, issues, location):
    if not isinstance(atom, dict):
        raise ExtractionInputError(f"{location}: predicate must be an object")
    required = {"attribute", "operator", "values"}
    if not required <= atom.keys() or atom.keys() - required - {"attribute_ref"}:
        raise ExtractionInputError(f"{location}: invalid predicate fields")
    attribute = _path(atom["attribute"], default_scope, issues, location)
    operator = atom["operator"]
    if not isinstance(operator, str) or operator.strip().upper() not in OPERATORS:
        raise ExtractionInputError(f"{location}: unsupported operator {operator!r}")
    operator = operator.strip().upper()
    values = atom["values"]
    if not isinstance(values, list):
        raise ExtractionInputError(f"{location}: values must be an array")
    for value in values:
        if type(value) not in {str, bool, int, float}:
            raise ExtractionInputError(f"{location}: values must be JSON scalars, not null")
        if isinstance(value, float) and not math.isfinite(value):
            raise ExtractionInputError(f"{location}: non-finite numeric value")
    reference = atom.get("attribute_ref")
    if reference is not None:
        reference = _path(reference, None, issues, location + ".attribute_ref")
        if values:
            raise ExtractionInputError(f"{location}: use attribute_ref or values, not both")
        if operator == "EXISTS":
            raise ExtractionInputError(f"{location}: EXISTS cannot use attribute_ref")
    elif operator in {"IN", "NOT_IN"}:
        if not values:
            raise ExtractionInputError(f"{location}: {operator} requires nonempty values")
    elif operator == "EXISTS":
        if len(values) != 1 or type(values[0]) is not bool:
            raise ExtractionInputError(f"{location}: EXISTS requires one Boolean value")
    elif len(values) != 1:
        raise ExtractionInputError(f"{location}: {operator} requires one literal or an attribute_ref")
    if operator in ORDER_OPERATORS and reference is None:
        if type(values[0]) not in {int, float}:
            issues.append(dict(severity="error", code="unresolved_numeric_threshold",
                               location=location, value=values[0],
                               message="Replace the natural-language threshold with a number or attribute_ref."))
    return dict(attribute=attribute, operator=operator,
                attribute_ref=reference, values=_unique(deepcopy(values)))


@dataclass(frozen=True)
class NormalizedRow:
    source_id: str | int | None
    policy_text: str
    rule: dict | None
    issues: tuple[dict, ...]
    raw: Any

    @property
    def ready(self):
        return self.rule is not None and not any(i["severity"] == "error" for i in self.issues)

    def document(self):
        return dict(id=self.source_id, policy_text=self.policy_text,
                    status="ready" if self.ready else "needs_correction",
                    rule=deepcopy(self.rule), issues=deepcopy(list(self.issues)),
                    raw=deepcopy(self.raw))


def normalize_row(row: Any) -> NormalizedRow:
    """Normalize one assertion, retaining malformed rows with explicit diagnostics."""
    issues = []
    source_id = row.get("id") if isinstance(row, dict) else None
    text = row.get("policy_text", "") if isinstance(row, dict) else ""
    try:
        if not isinstance(row, dict) or set(row) != {"id", "policy_text", "rule"}:
            raise ExtractionInputError("row requires exactly id, policy_text and rule")
        _source_key(source_id)
        if not isinstance(text, str):
            raise ExtractionInputError("policy_text must be a string")
        body = row["rule"]
        if not isinstance(body, dict) or set(body) != {
            "effect", "actions", "subjects", "objects", "constraints"
        }:
            raise ExtractionInputError("rule requires effect, actions, subjects, objects and constraints")
        effect = body["effect"]
        if not isinstance(effect, str) or effect.strip().lower() not in {"permit", "deny"}:
            raise ExtractionInputError("effect must be Permit or Deny")
        actions = body["actions"]
        if not isinstance(actions, list) or any(not isinstance(a, str) or not a.strip() for a in actions):
            raise ExtractionInputError("actions must be an array of nonempty strings")
        if not actions:
            issues.append(dict(severity="error", code="missing_action", location="actions",
                               message="No wildcard or synthetic action is inferred."))
        predicates = []
        for section, scope in [("subjects", "subject"), ("objects", "object"), ("constraints", None)]:
            atoms = body[section]
            if not isinstance(atoms, list):
                raise ExtractionInputError(f"{section} must be an array")
            for index, atom in enumerate(atoms):
                predicates.append(_predicate(atom, scope, issues, f"{section}[{index}]"))
        normalized = dict(effect=effect.strip().title(),
                          actions=sorted({a.strip() for a in actions}),
                          predicates=_unique(predicates))
        return NormalizedRow(source_id, text, normalized, tuple(issues), deepcopy(row))
    except ExtractionInputError as exc:
        issues.append(dict(severity="error", code="invalid_row", message=str(exc)))
        return NormalizedRow(source_id, text if isinstance(text, str) else "", None,
                             tuple(issues), deepcopy(row))


def _body_key(rule):
    return _canonical(dict(effect=rule["effect"], predicates=rule["predicates"]))


class ExtractedPolicyMaintainer:
    """Maintain exact-body pattern groups as rule batches arrive.

    Every incoming row is a trusted source assertion, as chosen by the caller.
    This is structured-rule integration/compaction, not request-based MBE. No
    conflict-resolution semantics or reviewer precision is inferred from rows.
    """

    def __init__(self):
        self.records = {}
        self.groups = {}
        self.version = 0
        self.history = []

    def policy_rules(self):
        output = []
        for key, members in sorted(self.groups.items()):
            body = json.loads(key)
            body["actions"] = sorted({a for member in members
                                      for a in self.records[member]["rule"]["actions"]})
            output.append(dict(rule_id=_digest(body)[:20], **body,
                               source_ids=[self.records[m]["id"] for m in sorted(members)]))
        return output

    def conflicts(self):
        by_predicate = {}
        for rule in self.policy_rules():
            entry = by_predicate.setdefault(_canonical(rule["predicates"]), {})
            entry[rule["effect"]] = rule
        found = []
        for entry in by_predicate.values():
            if set(entry) != {"Permit", "Deny"}:
                continue
            shared = sorted(set(entry["Permit"]["actions"]) & set(entry["Deny"]["actions"]))
            if shared:
                found.append(dict(kind="identical_conditions_opposite_effects", actions=shared,
                                  permit_rule_id=entry["Permit"]["rule_id"],
                                  deny_rule_id=entry["Deny"]["rule_id"]))
        return found

    def update(self, rows: list[dict], *, replace_existing: bool = False):
        if not isinstance(rows, list):
            raise ExtractionInputError("batch must be a JSON array")
        normalized = [normalize_row(r) for r in rows]
        # Reject ambiguous identity conflicts before touching any state.
        seen = {}
        for row in normalized:
            if row.ready:
                key = _source_key(row.source_id)
                if key in seen and _canonical(seen[key]) != _canonical(row.raw):
                    raise ExtractionInputError(f"conflicting duplicate id within batch: {row.source_id!r}")
                seen[key] = row.raw
                old = self.records.get(key)
                if old is not None and _canonical(old["raw"]) != _canonical(row.raw) and not replace_existing:
                    raise ExtractionInputError(
                        f"id {row.source_id!r} already exists with different content; "
                        "use replace_existing only for an intentional revision"
                    )
        before = self.policy_rules()
        added = changed = replayed = 0
        for row in normalized:
            if not row.ready:
                continue
            key = _source_key(row.source_id)
            old = self.records.get(key)
            if old is not None and _canonical(old["raw"]) == _canonical(row.raw):
                replayed += 1
                continue
            if old is not None:
                old_group = _body_key(old["rule"])
                self.groups[old_group].remove(key)
                if not self.groups[old_group]:
                    del self.groups[old_group]
                changed += 1
            else:
                added += 1
            self.records[key] = row.document()
            self.groups.setdefault(_body_key(row.rule), set()).add(key)
        after = self.policy_rules()
        if before != after:
            self.version += 1
        result = dict(batch_index=len(self.history), input_rows=len(rows),
                      integrated_rows=added, revised_rows=changed, replayed_rows=replayed,
                      rows_needing_correction=sum(not r.ready for r in normalized),
                      source_rules_total=len(self.records), policy_rules_total=len(after),
                      exact_body_groups_affected=len({_body_key(r.rule) for r in normalized if r.ready}),
                      policy_version=self.version)
        self.history.append(result)
        return result, normalized

    def state_document(self):
        return dict(format=FORMAT, version=self.version,
                    records=[deepcopy(r) for _, r in sorted(self.records.items())],
                    history=deepcopy(self.history))

    @classmethod
    def from_state(cls, document):
        if not isinstance(document, dict) or set(document) != {"format", "version", "records", "history"}:
            raise ExtractionInputError("invalid extracted policy state fields")
        if document["format"] != FORMAT:
            raise ExtractionInputError("unsupported extracted policy state format")
        if type(document["version"]) is not int or document["version"] < 0:
            raise ExtractionInputError("invalid policy version")
        if not isinstance(document["records"], list) or not isinstance(document["history"], list):
            raise ExtractionInputError("invalid state records/history")
        state = cls()
        for record in document["records"]:
            if not isinstance(record, dict) or "raw" not in record:
                raise ExtractionInputError("state record has no source assertion")
            normalized = normalize_row(record["raw"])
            if not normalized.ready or _canonical(normalized.document()) != _canonical(record):
                raise ExtractionInputError("state record differs from normalized source")
            key = _source_key(normalized.source_id)
            if key in state.records:
                raise ExtractionInputError("duplicate source id in policy state")
            state.records[key] = normalized.document()
            state.groups.setdefault(_body_key(normalized.rule), set()).add(key)
        state.version = document["version"]
        state.history = deepcopy(document["history"])
        return state


def _write_json(path, document):
    path.write_text(json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def integrate_extracted_file(input_path, output, *, batch_size=10, policy_path=None,
                             state_path=None, replace_existing=False):
    """P0 + batches of source assertions -> normalized policy and resumable state."""
    if type(batch_size) is not int or batch_size < 1:
        raise ExtractionInputError("batch_size must be a positive integer")
    if policy_path is not None and state_path is not None:
        raise ExtractionInputError("use an initial policy or a saved state, not both")
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ExtractionInputError("output directory must be empty; resume into a new output directory")
    input_path = Path(input_path)
    incoming = read_extracted_rows(input_path)
    state = ExtractedPolicyMaintainer.from_state(read_document(state_path)) if state_path else ExtractedPolicyMaintainer()
    normalized = []
    initial_report = None
    if policy_path:
        initial_report, initial = state.update(read_extracted_rows(policy_path))
        normalized.extend(dict(stage="initial_policy", **r.document()) for r in initial)
    reports = []
    # Validate/update entirely in memory before writing any deliverable.
    for start in range(0, len(incoming), batch_size):
        report, batch = state.update(incoming[start:start + batch_size], replace_existing=replace_existing)
        reports.append(report)
        normalized.extend(dict(stage="incoming", **r.document()) for r in batch)
    issues = Counter(i["code"] for row in normalized for i in row["issues"])
    rules = state.policy_rules()
    conflicts = state.conflicts()
    summary = dict(input_kind="natural_language_extracted_rules", input_rows=len(incoming),
                   input_sha256=hashlib.sha256(input_path.read_bytes()).hexdigest(),
                   source_authority="caller_supplied_policy_assertions", batches=len(reports),
                   initial_policy=initial_report, integrated_rows=sum(r["integrated_rows"] for r in reports),
                   revised_rows=sum(r["revised_rows"] for r in reports),
                   replayed_rows=sum(r["replayed_rows"] for r in reports),
                   rows_needing_correction=sum(r["rows_needing_correction"] for r in reports),
                   source_rules_total=len(state.records), policy_rules_total=len(rules),
                   source_effect_counts=dict(Counter(r["rule"]["effect"] for r in state.records.values())),
                   effect_counts=dict(Counter(r["effect"] for r in rules)),
                   policy_version=state.version, issue_counts=dict(issues),
                   exact_body_conflicts=len(conflicts),
                   conflict_check_scope="identical predicates with overlapping actions only",
                   mining_mode="exact_predicate_body_grouping_and_action_union",
                   access_events_generated=0,
                   operational_deployment=False)
    output.mkdir(parents=True, exist_ok=True)
    _write_json(output / "normalized_rows.json", normalized)
    _write_json(output / "rows_needing_correction.json", [r for r in normalized if r["status"] != "ready"])
    _write_json(output / "policy.json", dict(format="abac-extracted-policy-v1",
                policy_version=state.version, combining_algorithm="unspecified",
                rules=rules, conflicts=conflicts))
    _write_json(output / "state.json", state.state_document())
    _write_json(output / "batch_metrics.json", reports)
    _write_json(output / "summary.json", summary)
    return summary
