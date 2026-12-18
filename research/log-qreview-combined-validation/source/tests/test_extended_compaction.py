import unittest
from dataclasses import replace
from docs.compact_revision_policies import compact_extended
from src.incremental.policy import PolicyRule,policy_semantics


class ExtendedCompactionTests(unittest.TestCase):
    def test_merges_actions_and_preserves_permissions(self):
        users={"a":{"team":"a"},"b":{"team":"b"}}
        objects={"o":{"kind":"doc"}}
        read=PolicyRule("read",(("team",frozenset({"a"})),),(),frozenset({"read"}),source="accepted")
        write=replace(read,rule_id="write",actions=frozenset({"write"}))
        result,stats=compact_extended([read,write],users,objects)
        self.assertEqual(1,len(result))
        self.assertEqual(frozenset({"read","write"}),result[0].actions)
        self.assertEqual(1,stats["merged_rules"])
        self.assertEqual(policy_semantics([read,write],users,objects),policy_semantics(result,users,objects))

    def test_drops_only_semantically_redundant_conjunct(self):
        users={"a":{"team":"a","region":"x"},"b":{"team":"b","region":"x"}}
        objects={"o":{}}
        rule=PolicyRule("r",(("team",frozenset({"a"})),("region",frozenset({"x"}))),(),frozenset({"read"}),source="accepted")
        result,stats=compact_extended([rule],users,objects)
        self.assertEqual((("team",frozenset({"a"})),),result[0].subject_conditions)
        self.assertEqual(1,stats["removed_conjuncts"])

    def test_preserves_initial_rule_even_if_simplifiable(self):
        users={"a":{"team":"a","region":"x"}}
        objects={"o":{}}
        initial=PolicyRule("r",(("team",frozenset({"a"})),("region",frozenset({"x"}))),(),frozenset({"read"}),source="existing")
        result,stats=compact_extended([initial],users,objects)
        self.assertEqual([initial],result)
        self.assertEqual(0,stats["removed_conjuncts"])
