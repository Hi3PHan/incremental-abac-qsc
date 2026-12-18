from copy import deepcopy
import json
from itertools import product
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from src.incremental.extracted_json import (
    ExtractedPolicyMaintainer, ExtractionInputError,
    integrate_extracted_file, normalize_row, read_document,
)


def row(identity=1, *, actions=None, effect="Permit", constraints=None):
    return dict(id=identity, policy_text="Extracted assertion", rule=dict(
        actions=["read"] if actions is None else actions, effect=effect,
        subjects=[dict(attribute="role", operator="IN", values=["lecturer"])],
        objects=[dict(attribute="type", operator="IN", values=["record"])],
        constraints=[] if constraints is None else constraints,
    ))


class ExtractedPreprocessingTests(unittest.TestCase):
    def test_normalizes_scopes_without_losing_context_or_types(self):
        source = row(constraints=[
            dict(attribute="enviroment.system", operator="IN", values=["academic"]),
            dict(attribute="object.owner", operator="EQUALS", attribute_ref="subject.id", values=[]),
            dict(attribute="object.count", operator="LESS_THAN", values=[2]),
            dict(attribute="object.valid", operator="EQUALS", values=[True]),
        ])
        original = deepcopy(source)
        normalized = normalize_row(source)
        self.assertTrue(normalized.ready)
        predicates = {p["attribute"]: p for p in normalized.rule["predicates"]}
        self.assertEqual("subject.id", predicates["object.owner"]["attribute_ref"])
        self.assertEqual(2, predicates["object.count"]["values"][0])
        self.assertIs(True, predicates["object.valid"]["values"][0])
        self.assertIn("environment.system", predicates)
        self.assertIn("subject.role", predicates)
        self.assertEqual(original, source)
        self.assertEqual(original, normalized.raw)

    def test_predicate_in_wrong_section_keeps_its_explicit_scope(self):
        source = row()
        source["rule"]["objects"].append(dict(attribute="environment.status", operator="IN", values=["open"]))
        normalized = normalize_row(source)
        self.assertTrue(normalized.ready)
        self.assertIn("environment.status", [p["attribute"] for p in normalized.rule["predicates"]])

    def test_missing_actions_unscoped_and_text_thresholds_need_correction(self):
        cases = [
            (row(actions=[]), "missing_action"),
            (row(constraints=[dict(attribute="number", operator="IN", values=["limit"])]), "unscoped_attribute"),
            (row(constraints=[dict(attribute="subject.hours", operator="LESS_THAN", values=["prescribed limit"])]), "unresolved_numeric_threshold"),
        ]
        for source, code in cases:
            with self.subTest(code=code):
                normalized = normalize_row(source)
                self.assertFalse(normalized.ready)
                self.assertIn(code, [i["code"] for i in normalized.issues])
                self.assertEqual(source, normalized.raw)

    def test_unknown_operators_and_extra_fields_are_not_dropped(self):
        source = row(constraints=[dict(attribute="object.count", operator="GUESS", values=[1])])
        self.assertFalse(normalize_row(source).ready)
        source = row()
        source["rule"]["unknown_constraint"] = True
        self.assertFalse(normalize_row(source).ready)

    def test_boolean_number_and_string_literals_remain_distinct(self):
        source = row(constraints=[dict(attribute="object.value", operator="IN", values=[True, 1, 1.0, "1", True])])
        values = normalize_row(source).rule["predicates"]
        actual = next(p for p in values if p["attribute"] == "object.value")["values"]
        self.assertEqual({bool, int, float, str}, {type(v) for v in actual})
        self.assertEqual(4, len(actual))

    def test_invalid_reference_and_operator_shapes_are_rejected(self):
        for atom in [
            dict(attribute="object.owner", attribute_ref="subject.id", operator="EQUALS", values=["someone"]),
            dict(attribute="object.count", operator="LESS_THAN", values=[1, 2]),
            dict(attribute="object.owner", operator="IN", values=[]),
            dict(attribute="object.owner", operator="EXISTS", values=[1]),
        ]:
            with self.subTest(atom=atom):
                self.assertFalse(normalize_row(row(constraints=[atom])).ready)

    def test_duplicate_json_fields_and_nonfinite_numbers_are_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "input.json"
            for document in ['{"effect":"Permit","effect":"Deny"}', '[NaN]']:
                path.write_text(document)
                with self.assertRaises(ExtractionInputError):
                    read_document(path)


class ExtractedIncrementalTests(unittest.TestCase):
    def test_same_body_merges_actions_without_cross_product_expansion(self):
        state = ExtractedPolicyMaintainer()
        state.update([row(1), row(2, actions=["write"])])
        self.assertEqual(1, len(state.policy_rules()))
        self.assertEqual(["read", "write"], state.policy_rules()[0]["actions"])
        different = row(3, actions=["delete"])
        different["rule"]["subjects"][0]["values"] = ["student"]
        state.update([different])
        self.assertEqual(2, len(state.policy_rules()))
        lecturer = next(r for r in state.policy_rules() if "read" in r["actions"])
        self.assertNotIn("delete", lecturer["actions"])

    def test_permit_and_deny_are_kept_separately_and_conflict_is_reported(self):
        state = ExtractedPolicyMaintainer()
        state.update([row(1), row(2, effect="Deny")])
        self.assertEqual({"Permit", "Deny"}, {r["effect"] for r in state.policy_rules()})
        self.assertEqual(1, len(state.conflicts()))

    def test_replay_is_idempotent_and_resume_matches_uninterrupted_updates(self):
        state = ExtractedPolicyMaintainer()
        state.update([row(1)])
        version = state.version
        report, _ = state.update([row(1)])
        self.assertEqual(1, report["replayed_rows"])
        self.assertEqual(version, state.version)
        restored = ExtractedPolicyMaintainer.from_state(json.loads(json.dumps(state.state_document())))
        addition = row(2, actions=["write"])
        state.update([addition]); restored.update([addition])
        self.assertEqual(state.state_document(), restored.state_document())

    def test_collision_requires_explicit_revision_and_invalid_batch_is_atomic(self):
        state = ExtractedPolicyMaintainer()
        state.update([row(1)])
        before = state.state_document()
        with self.assertRaises(ExtractionInputError):
            state.update([row(2), row(1, actions=["write"])])
        self.assertEqual(before, state.state_document())
        state.update([row(1, actions=["write"])], replace_existing=True)
        self.assertEqual(["write"], state.policy_rules()[0]["actions"])
        with self.assertRaises(ExtractionInputError):
            state.update([row(3), row(3, actions=["delete"])])

    def test_scoped_constraints_prevent_unsafe_merging(self):
        state = ExtractedPolicyMaintainer()
        state.update([row(1, constraints=[dict(attribute="environment.system", operator="IN", values=["A"])]),
                      row(2, actions=["write"], constraints=[dict(attribute="environment.system", operator="IN", values=["B"])])])
        self.assertEqual(2, len(state.policy_rules()))

    def test_numeric_and_string_source_ids_are_different(self):
        state = ExtractedPolicyMaintainer()
        state.update([row(1), row("1")])
        self.assertEqual(2, len(state.records))

    def test_tampered_state_is_rejected(self):
        state = ExtractedPolicyMaintainer(); state.update([row(1)])
        document = state.state_document()
        document["records"][0]["rule"]["effect"] = "Deny"
        with self.assertRaises(ExtractionInputError):
            ExtractedPolicyMaintainer.from_state(document)

    def test_revisions_and_state_checks_distinguish_boolean_from_number(self):
        original = row(constraints=[dict(attribute="object.flag", operator="EQUALS", values=[True])])
        revision = deepcopy(original); revision["rule"]["constraints"][0]["values"] = [1]
        state = ExtractedPolicyMaintainer(); state.update([original])
        with self.assertRaises(ExtractionInputError):
            state.update([revision])
        document = state.state_document()
        flag = next(p for p in document["records"][0]["rule"]["predicates"] if p["attribute"] == "object.flag")
        flag["values"] = [1]
        with self.assertRaises(ExtractionInputError):
            ExtractedPolicyMaintainer.from_state(document)

    def test_action_grouping_preserves_permit_and_deny_permission_sets(self):
        sources = []
        for index, (role, system, action, effect) in enumerate(product(
            ["lecturer", "student"], ["A", "B"], ["read", "write"], ["Permit", "Deny"]
        )):
            source = row(index, actions=[action], effect=effect, constraints=[
                dict(attribute="environment.system", operator="IN", values=[system])])
            source["rule"]["subjects"][0]["values"] = [role]
            sources.append(source)
        state = ExtractedPolicyMaintainer()
        for start in range(0, len(sources), 3):
            state.update(sources[start:start+3])
        before = [normalize_row(s).rule for s in sources]
        after = state.policy_rules()

        def allowed(rules, role, system, action, effect):
            attrs = {"subject.role": role, "object.type": "record", "environment.system": system}
            return any(r["effect"] == effect and action in r["actions"]
                       and all(attrs.get(p["attribute"]) in p["values"] for p in r["predicates"])
                       for r in rules)

        for args in product(["lecturer", "student", "visitor"], ["A", "B", "C"],
                            ["read", "write", "delete"], ["Permit", "Deny"]):
            self.assertEqual(allowed(before, *args), allowed(after, *args), args)

    def test_cli_initial_policy_and_resume_without_access_logs(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as td:
            td = Path(td); initial = td / "initial.json"; incoming = td / "incoming.json"
            initial.write_text(json.dumps([row(1)])); incoming.write_text(json.dumps([row(2, actions=["write"]), row(3, actions=[])]))
            out = td / "first"
            proc = subprocess.run([sys.executable, str(root / "experiments/run_incremental.py"),
                                   "--input-json", str(incoming), "--initial-policy-json", str(initial),
                                   "--rule-batch-size", "1", "--output", str(out),
                                   "--config", str(td / "does_not_exist.yaml")],
                                  cwd=root, text=True, capture_output=True)
            self.assertEqual(0, proc.returncode, proc.stderr)
            summary = json.loads((out / "summary.json").read_text())
            self.assertEqual(1, summary["rows_needing_correction"])
            self.assertEqual(2, summary["source_rules_total"])
            self.assertEqual(1, summary["policy_rules_total"])
            self.assertEqual(0, summary["access_events_generated"])
            self.assertFalse((out / "holdout_trace.csv").exists())
            again = integrate_extracted_file(incoming, td / "second", state_path=out / "state.json")
            self.assertEqual(1, again["replayed_rows"])
            self.assertEqual(summary["policy_version"], again["policy_version"])
            with self.assertRaises(ExtractionInputError):
                integrate_extracted_file(incoming, out)


if __name__ == "__main__":
    unittest.main()
