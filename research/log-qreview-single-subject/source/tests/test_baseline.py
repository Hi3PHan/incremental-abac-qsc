from __future__ import annotations

import unittest
from pathlib import Path

import networkx as nx

from src.abac_parser import parse_abac_file
from src.biclique import Biclique, enumerate_bicliques
from src.incremental.policy import PolicyRule, evaluate_policy
from src.incremental.models import Decision


ROOT = Path(__file__).resolve().parents[1]
UNIVERSITY = ROOT / "datasets" / "abac-datasets" / "university.abac"


class BaselineTests(unittest.TestCase):
    def test_university_dataset_parses(self) -> None:
        users, resources, rules = parse_abac_file(UNIVERSITY)
        self.assertEqual(22, len(users))
        self.assertEqual(34, len(resources))
        self.assertEqual(10, len(rules))

    def test_policy_evaluator_permits_ground_truth_example(self) -> None:
        users, resources, raw_rules = parse_abac_file(UNIVERSITY)
        rules = [PolicyRule.from_abac_rule(rule) for rule in raw_rules]
        found_permit = False
        for user in users.values():
            for resource in resources.values():
                for action in sorted({a for rule in rules for a in rule.actions}):
                    decision, matched = evaluate_policy(rules, user, resource, action)
                    if decision is Decision.PERMIT:
                        self.assertTrue(matched)
                        found_permit = True
                        break
                if found_permit:
                    break
            if found_permit:
                break
        self.assertTrue(found_permit)

    def test_global_biclique_enumeration(self) -> None:
        graph = nx.Graph()
        graph.add_nodes_from(["u1", "u2"], bipartite=0)
        graph.add_nodes_from(["r1", "r2"], bipartite=1)
        graph.add_edges_from([
            ("u1", "r1"), ("u1", "r2"),
            ("u2", "r1"), ("u2", "r2"),
        ])
        result = enumerate_bicliques(graph, min_support=1)
        self.assertIn(
            Biclique(frozenset({"u1", "u2"}), frozenset({"r1", "r2"})),
            result,
        )


if __name__ == "__main__":
    unittest.main()
